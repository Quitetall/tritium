//! Typed Hugging Face configuration contract for Qwen4-MoE checkpoints.
//!
//! Qwen4-35B-A3B ships as `Qwen4MoeForConditionalGeneration` with the language
//! decoder nested below `text_config` (`model_type = "qwen4_moe_text"`). It keeps
//! the Qwen3.5 Gated DeltaNet / gated full-attention geometry, so those sections
//! reuse [`Qwen35DeltaNetConfig`], [`Qwen35FullAttentionConfig`] and
//! [`Qwen35RopeConfig`], and adds sparse MoE, hyper-connections, per-layer n-gram
//! embeddings (PLE) and the QSA token indexer.
//!
//! Reference: transformers commit 6259c23,
//! `models/qwen4_moe/configuration_qwen4_moe.py` (`Qwen4MoeTextConfig`,
//! `__post_init__` and `validate_architecture`) and `modeling_qwen4_moe.py`.
//!
//! Like [`crate::Qwen35CheckpointConfig`], every execution-relevant field must be
//! present. Only two fields fall back to reference defaults, because the real
//! checkpoint omits them: `seed` (1234) and `norm_topk_prob` (`True`). Fields
//! whose reference default differs from the checkpoint value (for example
//! `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by`, `hc_lowrank`)
//! are required, so a truncated config cannot silently change the graph.

use serde_json::{Map, Value};

use crate::NnError;
use crate::qwen35_config::{
    Qwen35DeltaNetConfig, Qwen35Dtype, Qwen35FullAttentionConfig, Qwen35MtpConfig,
    Qwen35OutputGate, Qwen35RopeConfig, Qwen35VisionScope, checked_width, finite_positive, invalid,
    parse_delta_net, parse_full_attention, parse_rope, reject_non_null, require_bool,
    require_exact_bool, require_exact_str, require_f64, require_object, require_u32, validate_axis,
};

const OUTER_MODEL_TYPE: &str = "qwen4_moe";
const OUTER_ARCHITECTURE: &str = "Qwen4MoeForConditionalGeneration";
const TEXT_MODEL_TYPE: &str = "qwen4_moe_text";
const MAX_CONFIG_BYTES: usize = 1_048_576;
const MAX_LAYERS: u32 = 4_096;
const MAX_AXIS: u32 = 16_000_000;
const MAX_CONTEXT: u32 = 16_000_000;
const MAX_EXPERTS: u32 = 65_536;
const MAX_HC_COUNT: u32 = 64;
const MAX_PLE_KERNEL: u32 = 4_096;
const MAX_NGRAM_SIZE: u32 = 16;
const MAX_NGRAM_HEADS: u32 = 4_096;
/// Upper bound on the per-head prime search start. The reference finds each head's
/// vocabulary by trial division, so this also bounds construction time.
const MAX_NGRAM_VOCAB_BASE: u32 = 1 << 31;

/// Reference default for `seed` (`Qwen4MoeTextConfig.seed: int = 1234`).
pub const QWEN4_MOE_DEFAULT_NGRAM_SEED: u64 = 1_234;

/// One decoder layer in a Qwen4-MoE schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4MoeLayerType {
    /// Gated DeltaNet, called `linear_attention` by the checkpoint.
    DeltaNet,
    /// Gated full attention with the QSA token indexer. The checkpoint calls it
    /// `full_attention`; `Qwen4MoeTextConfig.__post_init__` rewrites every
    /// `full_attention` entry to `indexed_attention`.
    IndexedAttention,
}

/// Sparse mixture-of-experts feed-forward block (`Qwen4MoeTextSparseMoeBlock`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MoeExpertConfig {
    /// Routed experts per layer.
    pub num_experts: u32,
    /// Experts selected per token.
    pub num_experts_per_tok: u32,
    /// Intermediate width of every routed expert.
    pub moe_intermediate_size: u32,
    /// Intermediate width of the always-on shared expert.
    pub shared_expert_intermediate_size: u32,
    /// Whether the selected top-k softmax probabilities are renormalised to sum
    /// to one. The checkpoint omits the key; `configuration_qwen4_moe.py` declares
    /// `norm_topk_prob: bool = True`, which `Qwen4MoeTextTopKRouter` reads.
    pub norm_topk_prob: bool,
}

/// Hyper-connection ("gated residual") geometry (`Qwen4MoeTextGatedResidual`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MoeHyperConnectionConfig {
    /// Residual streams; the decoder state is `hc_count * hidden_size` wide.
    pub hc_count: u32,
    /// Rank of the learned input mixer.
    pub hc_lowrank: u32,
}

/// Per-layer n-gram embedding (PLE) configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MoePleConfig {
    /// ONE-indexed decoder layer ids carrying PLE, sorted and de-duplicated as
    /// `__post_init__` does (`sorted(set(ple_layer_ids))`). The config docstring
    /// says "One-indexed decoder layer ids" and `Qwen4MoeTextDecoderLayer.__init__`
    /// tests `layer_idx + 1 in config.ple_layer_ids`; the checkpoint's `[2]` is
    /// therefore zero-based layer 1.
    pub layer_ids: Vec<u32>,
    /// Width of the concatenated per-head embeddings (`ple_embed_dim`).
    pub embed_dim: u32,
    /// Depthwise causal-conv kernel length (`ple_conv_kernel_size`).
    pub conv_kernel_size: u32,
    /// Largest n-gram order (`ngram_size`); orders `2..=ngram_size` are hashed.
    /// `Qwen4MoeTextPLELayer.__init__` also uses it as the conv dilation.
    pub ngram_size: u32,
    /// Independent hash heads per n-gram order.
    pub heads_per_ngram: u32,
    /// Lower bound of the per-head prime vocabularies.
    pub ngram_vocab_size_base: u32,
    /// Divisor the combined table row count is padded up to.
    pub make_ngram_vocab_size_divisible_by: u32,
    /// Seed of the per-layer hash multipliers.
    pub seed: u64,
    /// Number of checkpoint shards of each PLE table (storage layout only).
    pub split_ngram_parts: u32,
    /// Token used for history padding and as the segment boundary.
    pub eos_token_id: u32,
}

impl Qwen4MoePleConfig {
    /// Total hash heads: `(ngram_size - 1) * heads_per_ngram`.
    #[must_use]
    pub const fn ngram_heads(&self) -> u32 {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Embedding width of one table row: `embed_dim / ngram_heads`.
    #[must_use]
    pub const fn head_dim(&self) -> u32 {
        self.embed_dim / self.ngram_heads()
    }

    /// Dilation of the PLE depthwise conv (`conv_dilation = config.ngram_size`).
    #[must_use]
    pub const fn conv_dilation(&self) -> u32 {
        self.ngram_size
    }

    /// Index of this PLE module among all PLE modules (`ple_layer_index`) for the
    /// zero-based decoder layer `layer_idx`, or `None` when it has no PLE.
    #[must_use]
    pub fn ple_index_for_layer(&self, layer_idx: usize) -> Option<usize> {
        let one_based = u32::try_from(layer_idx).ok()?.checked_add(1)?;
        self.layer_ids.iter().position(|&id| id == one_based)
    }
}

/// QSA token-indexer configuration on indexed-attention layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MoeIndexerConfig {
    /// Indexer query heads.
    pub n_heads: u32,
    /// Indexer key heads (the reference requires exactly one).
    pub kv_heads: u32,
    /// Width of each indexer query/key head.
    pub head_dim: u32,
    /// Maximum tokens selected from complete compressed blocks per query.
    pub budget: u32,
    /// Consecutive token keys averaged into one index block.
    pub compress_ratio: u32,
}

/// Validated nested `text_config` of a Qwen4-MoE checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MoeTextConfig {
    /// Must be `qwen4_moe_text`.
    pub model_type: String,
    /// Language decoder blocks.
    pub num_hidden_layers: u32,
    /// Width of one residual stream.
    pub hidden_size: u32,
    /// Padded token vocabulary.
    pub vocab_size: u32,
    /// Maximum configured sequence length.
    pub max_position_embeddings: u32,
    /// Interval of the DeltaNet/attention schedule.
    pub full_attention_interval: u32,
    /// Exact layer-by-layer execution schedule.
    pub layer_types: Vec<Qwen4MoeLayerType>,
    /// Gated full-attention geometry.
    pub full_attention: Qwen35FullAttentionConfig,
    /// Gated DeltaNet geometry. Qwen4 selects the gated-norm activation with
    /// `output_gate_type` (falling back to `hidden_act`), so the checkpoint's
    /// `"sigmoid"` yields [`Qwen35OutputGate::Sigmoid`], unlike Qwen3.5's swish.
    pub delta_net: Qwen35DeltaNetConfig,
    /// RoPE/MRoPE parameters.
    pub rope: Qwen35RopeConfig,
    /// RMSNorm epsilon (all norms are `(1 + weight)` zero-centred).
    pub rms_norm_eps: f64,
    /// Source tensor storage type.
    pub source_dtype: Qwen35Dtype,
    /// Whether autoregressive cache semantics are enabled.
    pub use_cache: bool,
    /// Whether the token embedding and LM head are tied.
    pub tied_embeddings: bool,
    /// Beginning-of-sequence token, when declared.
    pub bos_token_id: Option<u32>,
    /// End-of-sequence token (first entry when the checkpoint lists several).
    pub eos_token_id: u32,
    /// Sparse MoE block.
    pub moe: Qwen4MoeExpertConfig,
    /// Hyper-connection residual streams.
    pub hyper_connection: Qwen4MoeHyperConnectionConfig,
    /// Per-layer n-gram embeddings; `None` when `ple_layer_ids` is empty.
    pub ple: Option<Qwen4MoePleConfig>,
    /// QSA indexer on indexed-attention layers.
    pub indexer: Qwen4MoeIndexerConfig,
    /// Bundled MTP drafter.
    pub mtp: Qwen35MtpConfig,
}

impl Qwen4MoeTextConfig {
    /// Parse the outer `config.json` and return its validated `text_config`.
    ///
    /// # Errors
    ///
    /// See [`Qwen4MoeCheckpointConfig::from_hf_config`].
    pub fn from_hf_config(config_json: &str) -> Result<Self, NnError> {
        Qwen4MoeCheckpointConfig::from_hf_config(config_json).map(|config| config.text)
    }

    /// Width of the hyper-connection state, `hc_count * hidden_size`.
    #[must_use]
    pub const fn hc_hidden_size(&self) -> u32 {
        self.hyper_connection.hc_count * self.hidden_size
    }
}

/// Validated outer Qwen4-MoE multimodal checkpoint configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MoeCheckpointConfig {
    /// Must be `qwen4_moe`.
    pub model_type: String,
    /// Must contain only `Qwen4MoeForConditionalGeneration`.
    pub architecture: String,
    /// Whether the source claims to omit its non-language components.
    pub language_model_only: bool,
    /// Whether the outer embedding declaration is tied.
    pub tied_embeddings: bool,
    /// Nested language contract.
    pub text: Qwen4MoeTextConfig,
    /// Explicitly deferred vision boundary.
    pub vision_scope: Qwen35VisionScope,
}

impl Qwen4MoeCheckpointConfig {
    /// Parse and validate a raw Hugging Face root `config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`NnError::MissingConfig`] for malformed JSON, missing/mistyped
    /// fields, contradictory schedules, unsafe geometry, invalid MoE / PLE /
    /// indexer settings, or an unsupported architecture or numeric semantic.
    pub fn from_hf_config(config_json: &str) -> Result<Self, NnError> {
        if config_json.len() > MAX_CONFIG_BYTES {
            return Err(invalid("config.json exceeds 1 MiB safety limit"));
        }
        let value: Value = serde_json::from_str(config_json)
            .map_err(|error| invalid(format!("invalid config.json: {error}")))?;
        let root = value
            .as_object()
            .ok_or_else(|| invalid("config.json root must be an object"))?;

        require_exact_str(root, "model_type", "root", OUTER_MODEL_TYPE)?;
        let architectures = root
            .get("architectures")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("root.architectures"))?;
        if architectures.len() != 1
            || architectures.first().and_then(Value::as_str) != Some(OUTER_ARCHITECTURE)
        {
            return Err(invalid(format!(
                "root.architectures must contain only {OUTER_ARCHITECTURE}"
            )));
        }
        let language_model_only = require_bool(root, "language_model_only", "root")?;
        if language_model_only {
            return Err(invalid(
                "root.language_model_only=true contradicts the required multimodal wrapper",
            ));
        }
        let tied_embeddings = require_bool(root, "tie_word_embeddings", "root")?;
        let vision = require_object(root, "vision_config", "root")?;
        if vision.is_empty() {
            return Err(invalid("root.vision_config must not be empty"));
        }
        let text = parse_text_config(require_object(root, "text_config", "root")?)?;
        if tied_embeddings != text.tied_embeddings {
            return Err(invalid(
                "root.tie_word_embeddings and text_config.tie_word_embeddings disagree",
            ));
        }
        Ok(Self {
            model_type: OUTER_MODEL_TYPE.to_owned(),
            architecture: OUTER_ARCHITECTURE.to_owned(),
            language_model_only,
            tied_embeddings,
            text,
            vision_scope: Qwen35VisionScope::PresentDeferred,
        })
    }
}

const PATH: &str = "text_config";

fn parse_text_config(object: &Map<String, Value>) -> Result<Qwen4MoeTextConfig, NnError> {
    require_exact_str(object, "model_type", PATH, TEXT_MODEL_TYPE)?;
    require_exact_str(object, "hidden_act", PATH, "silu")?;
    require_exact_str(object, "dtype", PATH, "bfloat16")?;
    require_exact_str(object, "mamba_ssm_dtype", PATH, "float32")?;
    require_exact_bool(object, "attention_bias", PATH, false)?;
    require_exact_bool(object, "use_cache", PATH, true)?;
    reject_non_null(object, "rope_scaling", PATH)?;
    if require_f64(object, "attention_dropout", PATH)? != 0.0 {
        return Err(invalid(
            "text_config.attention_dropout must be exactly zero",
        ));
    }

    let num_hidden_layers = require_u32(object, "num_hidden_layers", PATH)?;
    let hidden_size = require_u32(object, "hidden_size", PATH)?;
    let vocab_size = require_u32(object, "vocab_size", PATH)?;
    let max_position_embeddings = require_u32(object, "max_position_embeddings", PATH)?;
    let full_attention_interval = require_u32(object, "full_attention_interval", PATH)?;
    let rms_norm_eps = require_f64(object, "rms_norm_eps", PATH)?;
    let tied_embeddings = require_bool(object, "tie_word_embeddings", PATH)?;
    validate_axis(
        num_hidden_layers,
        MAX_LAYERS,
        "text_config.num_hidden_layers",
    )?;
    validate_axis(hidden_size, MAX_AXIS, "text_config.hidden_size")?;
    validate_axis(vocab_size, MAX_AXIS, "text_config.vocab_size")?;
    validate_axis(
        max_position_embeddings,
        MAX_CONTEXT,
        "text_config.max_position_embeddings",
    )?;
    validate_axis(
        full_attention_interval,
        MAX_LAYERS,
        "text_config.full_attention_interval",
    )?;
    if !finite_positive(rms_norm_eps) {
        return Err(invalid(
            "text_config.rms_norm_eps must be finite and positive",
        ));
    }

    let bos_token_id = optional_token(object, "bos_token_id", vocab_size)?;
    let eos_token_id = optional_token(object, "eos_token_id", vocab_size)?
        .ok_or_else(|| invalid("text_config.eos_token_id must be set"))?;

    let layer_types = parse_layer_types(object, num_hidden_layers, full_attention_interval)?;
    let full_attention = parse_full_attention(object)?;
    let mut delta_net = parse_delta_net(object)?;
    delta_net.output_gate = parse_output_gate(object)?;
    let rope = parse_rope(object, full_attention.head_dim)?;
    let moe = parse_moe(object)?;
    let hyper_connection = parse_hyper_connection(object, hidden_size)?;
    let ple = parse_ple(object, hidden_size, &layer_types, eos_token_id)?;
    let indexer = parse_indexer(object, rope.rotary_dim)?;
    let mtp_num_hidden_layers = require_u32(object, "mtp_num_hidden_layers", PATH)?;
    if mtp_num_hidden_layers > MAX_LAYERS {
        return Err(invalid("text_config.mtp_num_hidden_layers exceeds limit"));
    }
    let mtp = Qwen35MtpConfig {
        num_hidden_layers: mtp_num_hidden_layers,
        dedicated_embeddings: require_bool(object, "mtp_use_dedicated_embeddings", PATH)?,
    };

    Ok(Qwen4MoeTextConfig {
        model_type: TEXT_MODEL_TYPE.to_owned(),
        num_hidden_layers,
        hidden_size,
        vocab_size,
        max_position_embeddings,
        full_attention_interval,
        layer_types,
        full_attention,
        delta_net,
        rope,
        rms_norm_eps,
        source_dtype: Qwen35Dtype::Bfloat16,
        use_cache: true,
        tied_embeddings,
        bos_token_id,
        eos_token_id,
        moe,
        hyper_connection,
        ple,
        indexer,
        mtp,
    })
}

/// `output_gate_type or hidden_act`, restricted to the reference's
/// `{"sigmoid", "silu"}` (`validate_architecture`).
fn parse_output_gate(object: &Map<String, Value>) -> Result<Qwen35OutputGate, NnError> {
    let gate = match object.get("output_gate_type") {
        None | Some(Value::Null) => "silu",
        Some(value) => value
            .as_str()
            .ok_or_else(|| invalid("text_config.output_gate_type"))?,
    };
    match gate {
        "sigmoid" => Ok(Qwen35OutputGate::Sigmoid),
        "silu" => Ok(Qwen35OutputGate::Swish),
        other => Err(invalid(format!(
            "unsupported text_config.output_gate_type `{other}`"
        ))),
    }
}

/// An `int` or non-empty `list[int]` token id (first entry wins, as in
/// `Qwen4MoeTextNGramEmbedding.__init__`); `None` when absent or null.
fn optional_token(
    object: &Map<String, Value>,
    key: &str,
    vocab_size: u32,
) -> Result<Option<u32>, NnError> {
    let value = match object.get(key) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(values)) => values
            .first()
            .ok_or_else(|| invalid(format!("{PATH}.{key} must not be an empty list")))?,
        Some(value) => value,
    };
    let token = value
        .as_u64()
        .and_then(|token| u32::try_from(token).ok())
        .ok_or_else(|| invalid(format!("{PATH}.{key}")))?;
    if token >= vocab_size {
        return Err(invalid(format!("{PATH}.{key} is outside the vocabulary")));
    }
    Ok(Some(token))
}

fn parse_layer_types(
    object: &Map<String, Value>,
    num_hidden_layers: u32,
    full_attention_interval: u32,
) -> Result<Vec<Qwen4MoeLayerType>, NnError> {
    let values = object
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("text_config.layer_types"))?;
    let expected_len = usize::try_from(num_hidden_layers)
        .map_err(|_| invalid("text_config.num_hidden_layers exceeds usize"))?;
    if values.len() != expected_len {
        return Err(invalid(
            "text_config.layer_types length must equal num_hidden_layers",
        ));
    }
    let mut layer_types = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        let layer = match value.as_str() {
            Some("linear_attention") => Qwen4MoeLayerType::DeltaNet,
            Some("full_attention" | "indexed_attention") => Qwen4MoeLayerType::IndexedAttention,
            _ => return Err(invalid(format!("text_config.layer_types[{index}]"))),
        };
        let layer_number =
            u32::try_from(index + 1).map_err(|_| invalid("layer schedule index overflow"))?;
        let expected = if layer_number.is_multiple_of(full_attention_interval) {
            Qwen4MoeLayerType::IndexedAttention
        } else {
            Qwen4MoeLayerType::DeltaNet
        };
        if layer != expected {
            return Err(invalid(format!(
                "text_config.layer_types[{index}] contradicts full_attention_interval"
            )));
        }
        layer_types.push(layer);
    }
    Ok(layer_types)
}

fn parse_moe(object: &Map<String, Value>) -> Result<Qwen4MoeExpertConfig, NnError> {
    let num_experts = require_u32(object, "num_experts", PATH)?;
    let num_experts_per_tok = require_u32(object, "num_experts_per_tok", PATH)?;
    let moe_intermediate_size = require_u32(object, "moe_intermediate_size", PATH)?;
    let shared_expert_intermediate_size =
        require_u32(object, "shared_expert_intermediate_size", PATH)?;
    validate_axis(num_experts, MAX_EXPERTS, "text_config.num_experts")?;
    validate_axis(
        num_experts_per_tok,
        num_experts,
        "text_config.num_experts_per_tok (must be in [1, num_experts])",
    )?;
    validate_axis(
        moe_intermediate_size,
        MAX_AXIS,
        "text_config.moe_intermediate_size",
    )?;
    validate_axis(
        shared_expert_intermediate_size,
        MAX_AXIS,
        "text_config.shared_expert_intermediate_size",
    )?;
    // Absent from the checkpoint: `configuration_qwen4_moe.py` declares
    // `norm_topk_prob: bool = True`, so the effective value is True.
    let norm_topk_prob = match object.get("norm_topk_prob") {
        None | Some(Value::Null) => true,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| invalid("text_config.norm_topk_prob"))?,
    };
    Ok(Qwen4MoeExpertConfig {
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        norm_topk_prob,
    })
}

fn parse_hyper_connection(
    object: &Map<String, Value>,
    hidden_size: u32,
) -> Result<Qwen4MoeHyperConnectionConfig, NnError> {
    let hc_count = require_u32(object, "hc_count", PATH)?;
    let hc_lowrank = require_u32(object, "hc_lowrank", PATH)?;
    if hc_count <= 1 || hc_count > MAX_HC_COUNT {
        return Err(invalid(
            "text_config.hc_count must be > 1 (validate_architecture) and within limit",
        ));
    }
    validate_axis(hc_lowrank, MAX_AXIS, "text_config.hc_lowrank")?;
    checked_width(hc_count, hidden_size, "hyper-connection state width")?;
    Ok(Qwen4MoeHyperConnectionConfig {
        hc_count,
        hc_lowrank,
    })
}

fn parse_ple(
    object: &Map<String, Value>,
    hidden_size: u32,
    layer_types: &[Qwen4MoeLayerType],
    eos_token_id: u32,
) -> Result<Option<Qwen4MoePleConfig>, NnError> {
    let mut layer_ids = match object.get("ple_layer_ids") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => value
            .as_array()
            .ok_or_else(|| invalid("text_config.ple_layer_ids"))?
            .iter()
            .enumerate()
            .map(|(index, id)| {
                id.as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| invalid(format!("text_config.ple_layer_ids[{index}]")))
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    layer_ids.sort_unstable();
    layer_ids.dedup();
    if layer_ids.is_empty() {
        return Ok(None);
    }
    for &id in &layer_ids {
        let Some(index) = id.checked_sub(1).and_then(|i| usize::try_from(i).ok()) else {
            return Err(invalid("text_config.ple_layer_ids are one-indexed (>= 1)"));
        };
        match layer_types.get(index) {
            Some(Qwen4MoeLayerType::DeltaNet) => {}
            Some(Qwen4MoeLayerType::IndexedAttention) => {
                return Err(invalid(format!(
                    "text_config.ple_layer_ids: PLE is only supported on linear_attention layers, got {id}"
                )));
            }
            None => {
                return Err(invalid(format!(
                    "text_config.ple_layer_ids: {id} exceeds num_hidden_layers"
                )));
            }
        }
    }

    let embed_dim = match object.get("ple_embed_dim") {
        None | Some(Value::Null) => hidden_size,
        Some(_) => require_u32(object, "ple_embed_dim", PATH)?,
    };
    let conv_kernel_size = require_u32(object, "ple_conv_kernel_size", PATH)?;
    let ngram_size = require_u32(object, "ngram_size", PATH)?;
    let heads_per_ngram = require_u32(object, "heads_per_ngram", PATH)?;
    let ngram_vocab_size_base = require_u32(object, "ngram_vocab_size_base", PATH)?;
    let make_ngram_vocab_size_divisible_by =
        require_u32(object, "make_ngram_vocab_size_divisible_by", PATH)?;
    let split_ngram_parts = require_u32(object, "split_ngram_parts", PATH)?;
    let seed = match object.get("seed") {
        None | Some(Value::Null) => QWEN4_MOE_DEFAULT_NGRAM_SEED,
        Some(value) => value.as_u64().ok_or_else(|| invalid("text_config.seed"))?,
    };

    validate_axis(embed_dim, MAX_AXIS, "text_config.ple_embed_dim")?;
    validate_axis(
        conv_kernel_size,
        MAX_PLE_KERNEL,
        "text_config.ple_conv_kernel_size",
    )?;
    if !(2..=MAX_NGRAM_SIZE).contains(&ngram_size) {
        return Err(invalid("text_config.ngram_size must be in [2, 16]"));
    }
    validate_axis(
        heads_per_ngram,
        MAX_NGRAM_HEADS,
        "text_config.heads_per_ngram",
    )?;
    let ngram_heads = checked_width(ngram_size - 1, heads_per_ngram, "PLE n-gram heads")?;
    if ngram_heads > MAX_NGRAM_HEADS || !embed_dim.is_multiple_of(ngram_heads) {
        return Err(invalid(
            "text_config.ple_embed_dim must be divisible by (ngram_size - 1) * heads_per_ngram",
        ));
    }
    if !(2..=MAX_NGRAM_VOCAB_BASE).contains(&ngram_vocab_size_base) {
        return Err(invalid(
            "text_config.ngram_vocab_size_base must be in [2, 2^31]",
        ));
    }
    validate_axis(
        make_ngram_vocab_size_divisible_by,
        MAX_AXIS,
        "text_config.make_ngram_vocab_size_divisible_by",
    )?;
    validate_axis(split_ngram_parts, MAX_AXIS, "text_config.split_ngram_parts")?;
    let conv_reach = conv_kernel_size
        .checked_sub(1)
        .and_then(|k| k.checked_mul(ngram_size));
    if conv_reach.is_none_or(|reach| reach > MAX_PLE_KERNEL * MAX_NGRAM_SIZE) {
        return Err(invalid("PLE conv receptive field exceeds limit"));
    }

    Ok(Some(Qwen4MoePleConfig {
        layer_ids,
        embed_dim,
        conv_kernel_size,
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by,
        seed,
        split_ngram_parts,
        eos_token_id,
    }))
}

fn parse_indexer(
    object: &Map<String, Value>,
    rotary_dim: u32,
) -> Result<Qwen4MoeIndexerConfig, NnError> {
    let n_heads = require_u32(object, "indexer_n_heads", PATH)?;
    let kv_heads = require_u32(object, "indexer_kv_heads", PATH)?;
    let head_dim = require_u32(object, "indexer_head_dim", PATH)?;
    let budget = require_u32(object, "indexer_budget", PATH)?;
    let compress_ratio = require_u32(object, "indexer_compress_ratio", PATH)?;
    validate_axis(n_heads, MAX_AXIS, "text_config.indexer_n_heads")?;
    validate_axis(head_dim, MAX_AXIS, "text_config.indexer_head_dim")?;
    validate_axis(budget, MAX_CONTEXT, "text_config.indexer_budget")?;
    validate_axis(
        compress_ratio,
        MAX_CONTEXT,
        "text_config.indexer_compress_ratio",
    )?;
    checked_width(n_heads, head_dim, "indexer query width")?;
    if kv_heads != 1 {
        return Err(invalid("text_config.indexer_kv_heads must be 1"));
    }
    if !budget.is_multiple_of(compress_ratio) {
        return Err(invalid(
            "text_config.indexer_budget must be divisible by indexer_compress_ratio",
        ));
    }
    if rotary_dim > head_dim {
        return Err(invalid(
            "attention rotary dimension must fit the QSA indexer head",
        ));
    }
    Ok(Qwen4MoeIndexerConfig {
        n_heads,
        kv_heads,
        head_dim,
        budget,
        compress_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const QWEN4_35B_A3B_CONFIG: &str = include_str!("../tests/fixtures/qwen4-35b-a3b-config.json");

    fn real_value() -> Value {
        serde_json::from_str(QWEN4_35B_A3B_CONFIG).expect("real config fixture")
    }

    fn parse(value: &Value) -> Result<Qwen4MoeCheckpointConfig, NnError> {
        Qwen4MoeCheckpointConfig::from_hf_config(&value.to_string())
    }

    fn mutated(key: &str, replacement: Value) -> Value {
        let mut value = real_value();
        value["text_config"][key] = replacement;
        value
    }

    #[test]
    fn real_checkpoint_config_parses_with_expected_geometry() {
        let config = Qwen4MoeCheckpointConfig::from_hf_config(QWEN4_35B_A3B_CONFIG)
            .expect("parse real Qwen4-35B-A3B config");
        let text = &config.text;
        assert_eq!(config.architecture, OUTER_ARCHITECTURE);
        assert!(!config.tied_embeddings);
        assert_eq!(text.num_hidden_layers, 40);
        assert_eq!(text.hidden_size, 2_048);
        assert_eq!(text.vocab_size, 248_320);
        assert_eq!(text.eos_token_id, 248_044);
        assert_eq!(text.bos_token_id, Some(248_044));
        assert_eq!(text.rms_norm_eps, 1e-6);
        assert_eq!(text.max_position_embeddings, 1_048_576);
        assert_eq!(text.layer_types.len(), 40);
        for (index, layer) in text.layer_types.iter().enumerate() {
            let expected = if (index + 1) % 4 == 0 {
                Qwen4MoeLayerType::IndexedAttention
            } else {
                Qwen4MoeLayerType::DeltaNet
            };
            assert_eq!(*layer, expected, "layer {index}");
        }

        let attention = &text.full_attention;
        assert_eq!(
            (
                attention.num_heads,
                attention.num_key_value_heads,
                attention.head_dim
            ),
            (16, 2, 256)
        );
        let delta = &text.delta_net;
        assert_eq!(
            (
                delta.conv_kernel_dim,
                delta.num_key_heads,
                delta.num_value_heads,
                delta.key_head_dim,
                delta.value_head_dim
            ),
            (4, 16, 32, 128, 128)
        );
        assert_eq!(delta.output_gate, Qwen35OutputGate::Sigmoid);
        assert_eq!(text.rope.rotary_dim, 64);
        assert_eq!(text.rope.theta, 10_000_000.0);
        assert_eq!(text.rope.mrope_section, [11, 11, 10]);
        assert!(text.rope.mrope_interleaved);

        assert_eq!(
            text.moe,
            Qwen4MoeExpertConfig {
                num_experts: 256,
                num_experts_per_tok: 8,
                moe_intermediate_size: 512,
                shared_expert_intermediate_size: 512,
                norm_topk_prob: true,
            }
        );
        assert_eq!(
            text.hyper_connection,
            Qwen4MoeHyperConnectionConfig {
                hc_count: 4,
                hc_lowrank: 256,
            }
        );
        assert_eq!(text.hc_hidden_size(), 8_192);

        let ple = text.ple.as_ref().expect("checkpoint enables PLE");
        assert_eq!(
            *ple,
            Qwen4MoePleConfig {
                layer_ids: vec![2],
                embed_dim: 2_048,
                conv_kernel_size: 4,
                ngram_size: 3,
                heads_per_ngram: 8,
                ngram_vocab_size_base: 10_000_000,
                make_ngram_vocab_size_divisible_by: 512,
                seed: 1_234,
                split_ngram_parts: 128,
                eos_token_id: 248_044,
            }
        );
        assert_eq!(ple.ngram_heads(), 16);
        assert_eq!(ple.head_dim(), 128);
        assert_eq!(ple.conv_dilation(), 3);
        // One-indexed id 2 is zero-based decoder layer 1, the only PLE module.
        assert_eq!(ple.ple_index_for_layer(1), Some(0));
        assert_eq!(ple.ple_index_for_layer(2), None);
        assert_eq!(ple.ple_index_for_layer(0), None);

        assert_eq!(
            text.indexer,
            Qwen4MoeIndexerConfig {
                n_heads: 4,
                kv_heads: 1,
                head_dim: 128,
                budget: 2_048,
                compress_ratio: 4,
            }
        );
        assert_eq!(text.mtp.num_hidden_layers, 1);
        assert!(!text.mtp.dedicated_embeddings);
        assert_eq!(
            Qwen4MoeTextConfig::from_hf_config(QWEN4_35B_A3B_CONFIG).expect("text"),
            config.text
        );
    }

    #[test]
    fn indexed_attention_spelling_and_explicit_defaults_are_accepted() {
        let mut value = real_value();
        value["text_config"]["layer_types"][3] = json!("indexed_attention");
        value["text_config"]["norm_topk_prob"] = json!(false);
        value["text_config"]["seed"] = json!(99);
        value["text_config"]["ple_layer_ids"] = json!([6, 2, 2]);
        value["text_config"]["eos_token_id"] = json!([248_044, 248_046]);
        let text = parse(&value).expect("parse").text;
        assert_eq!(text.layer_types[3], Qwen4MoeLayerType::IndexedAttention);
        assert!(!text.moe.norm_topk_prob);
        let ple = text.ple.expect("ple");
        assert_eq!(ple.seed, 99);
        assert_eq!(ple.layer_ids, [2, 6]);
        assert_eq!(ple.ple_index_for_layer(5), Some(1));
        assert_eq!(text.eos_token_id, 248_044);

        let no_ple = parse(&mutated("ple_layer_ids", json!([]))).expect("parse");
        assert!(no_ple.text.ple.is_none());
    }

    #[test]
    fn inconsistent_schedules_are_rejected() {
        let mut wrong_pattern = real_value();
        wrong_pattern["text_config"]["layer_types"][0] = json!("full_attention");
        assert!(parse(&wrong_pattern).is_err());

        let mut unknown = real_value();
        unknown["text_config"]["layer_types"][0] = json!("sliding_attention");
        assert!(parse(&unknown).is_err());

        assert!(parse(&mutated("num_hidden_layers", json!(39))).is_err());
        assert!(parse(&mutated("full_attention_interval", json!(5))).is_err());
    }

    #[test]
    fn invalid_moe_and_hyper_connection_settings_are_rejected() {
        for (key, replacement) in [
            ("num_experts_per_tok", json!(257)),
            ("num_experts_per_tok", json!(0)),
            ("num_experts", json!(0)),
            ("moe_intermediate_size", json!(0)),
            ("shared_expert_intermediate_size", json!(0)),
            ("norm_topk_prob", json!("yes")),
            ("hc_count", json!(1)),
            ("hc_count", json!(0)),
            ("hc_lowrank", json!(0)),
            ("hidden_size", json!(8_000_000)),
        ] {
            assert!(
                parse(&mutated(key, replacement.clone())).is_err(),
                "accepted {key}={replacement}"
            );
        }
    }

    #[test]
    fn invalid_ple_settings_are_rejected() {
        for (key, replacement) in [
            // One-indexed: 0 is invalid, 41 is past the last layer.
            ("ple_layer_ids", json!([0])),
            ("ple_layer_ids", json!([41])),
            // Layer id 4 is zero-based layer 3, an attention layer.
            ("ple_layer_ids", json!([4])),
            ("ple_layer_ids", json!("2")),
            ("ple_embed_dim", json!(2_050)),
            ("ple_embed_dim", json!(0)),
            ("heads_per_ngram", json!(0)),
            ("ngram_size", json!(1)),
            ("ngram_size", json!(17)),
            ("ple_conv_kernel_size", json!(0)),
            ("ngram_vocab_size_base", json!(1)),
            ("ngram_vocab_size_base", json!(4_294_967_295_u64)),
            ("make_ngram_vocab_size_divisible_by", json!(0)),
            ("seed", json!(-1)),
            ("eos_token_id", Value::Null),
            ("eos_token_id", json!([])),
            ("eos_token_id", json!(248_320)),
        ] {
            assert!(
                parse(&mutated(key, replacement.clone())).is_err(),
                "accepted {key}={replacement}"
            );
        }
        for key in [
            "ngram_size",
            "heads_per_ngram",
            "ngram_vocab_size_base",
            "make_ngram_vocab_size_divisible_by",
            "ple_conv_kernel_size",
            "split_ngram_parts",
        ] {
            let mut value = real_value();
            value["text_config"]
                .as_object_mut()
                .expect("text object")
                .remove(key);
            assert!(parse(&value).is_err(), "accepted missing {key}");
        }
    }

    #[test]
    fn invalid_indexer_attention_and_numeric_semantics_are_rejected() {
        for (key, replacement) in [
            ("indexer_kv_heads", json!(2)),
            ("indexer_budget", json!(2_047)),
            ("indexer_compress_ratio", json!(0)),
            ("indexer_head_dim", json!(32)),
            ("num_key_value_heads", json!(3)),
            ("output_gate_type", json!("gelu")),
            ("hidden_act", json!("gelu")),
            ("dtype", json!("float16")),
            ("mamba_ssm_dtype", json!("bfloat16")),
            ("attention_bias", json!(true)),
            ("attention_dropout", json!(0.1)),
            ("use_cache", json!(false)),
            ("rms_norm_eps", json!(0.0)),
            ("model_type", json!("qwen3_5_text")),
        ] {
            assert!(
                parse(&mutated(key, replacement.clone())).is_err(),
                "accepted {key}={replacement}"
            );
        }
        let mut rope = real_value();
        rope["text_config"]["rope_parameters"]["mrope_section"] = json!([11, 11, 11]);
        assert!(parse(&rope).is_err());

        let mut silu = mutated("output_gate_type", Value::Null);
        assert_eq!(
            parse(&silu)
                .expect("hidden_act fallback")
                .text
                .delta_net
                .output_gate,
            Qwen35OutputGate::Swish
        );
        silu["text_config"]["output_gate_type"] = json!("silu");
        assert!(parse(&silu).is_ok());
    }

    #[test]
    fn invalid_outer_wrapper_is_rejected() {
        let mut architecture = real_value();
        architecture["architectures"] = json!(["Qwen3_5ForConditionalGeneration"]);
        assert!(parse(&architecture).is_err());

        let mut tied = real_value();
        tied["tie_word_embeddings"] = json!(true);
        assert!(parse(&tied).is_err());

        let mut language_only = real_value();
        language_only["language_model_only"] = json!(true);
        assert!(parse(&language_only).is_err());

        let mut flat = real_value();
        flat["text_config"] = json!({});
        assert!(parse(&flat).is_err());
        assert!(Qwen4MoeCheckpointConfig::from_hf_config("[]").is_err());
    }
}
