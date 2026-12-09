//! Qwen4-MoE (Qwen4-35B-A3B) from llama.cpp's `qwen4exp` GGUF, on the host path.
//!
//! The reader maps every GGUF tensor back to the Hugging Face tensor it came from
//! and **undoes each transform llama.cpp's converter applied**
//! (`conversion/qwen4exp.py` on top of `qwen.py`'s `Qwen3NextModel`,
//! `_LinearAttentionVReorderBase` and `Qwen2MoeModel`, llama.cpp commit 78ab1ed):
//!
//! | HF tensor (`model.language_model.…`) | GGUF | converter | undone here |
//! |---|---|---|---|
//! | `embed_tokens` | `token_embd` | none | none |
//! | `lm_head` (untied) | `output` | none | none |
//! | `*.hc_norm` (attn, mlp, final mixer) | `blk.N.hc_{attn,ffn}_norm`, `output_hc_norm` | `w + 1` | `g − 1` |
//! | `*.input_mix_weight_down` + `block_inject_weight` | `blk.N.hc_{attn,ffn}_down_inject` | rows concatenated `[down; inject]` | split at row `hc_lowrank` |
//! | `*.input_mix_weight_up` | `blk.N.hc_{attn,ffn}_up`, `output_hc_up` | none | none |
//! | `hyper_connection_mixer.input_mix_weight_down` | `output_hc_down` | none | none |
//! | `linear_attn.in_proj_qkv` + `in_proj_z` | `attn_qkv_gate` | V rows and z rows tiled, then `[qkv; z]` | split, V/z rows regrouped |
//! | `linear_attn.in_proj_b` + `in_proj_a` | `ssm_beta_alpha` | rows tiled, then `[b; a]` | split, regrouped |
//! | `linear_attn.out_proj` | `ssm_out` | input columns tiled | columns regrouped |
//! | `linear_attn.conv1d` | `ssm_conv1d` | squeezed, V channels tiled | V channels regrouped |
//! | `linear_attn.A_log` | `ssm_a` | `−exp(A_log)`, tiled | `ln(−a)`, regrouped |
//! | `linear_attn.dt_bias` | `ssm_dt.bias` | tiled | regrouped |
//! | `linear_attn.norm` | `ssm_norm` | none (the `norm.weight` rule skips it) | none |
//! | `self_attn.{q,k,v,o}_proj` | `attn_{q,k,v,output}` | none (q keeps its per-head `[q; gate]` interleave) | none |
//! | `self_attn.{q,k}_norm` | `attn_{q,k}_norm` | `w + 1` | `g − 1` |
//! | `self_attn.indexer.*` | `indexer.*` | split / `+1` | unused: dense attention |
//! | `mlp.gate` | `ffn_gate_inp` | none | none |
//! | `mlp.experts.gate_up_proj` | `ffn_gate_exps`, `ffn_up_exps` | split at `I` (gate first) | read per expert |
//! | `mlp.experts.down_proj` | `ffn_down_exps` | none | read per expert |
//! | `mlp.shared_expert.{gate,up,down}_proj` | `ffn_{gate,up,down}_shexp` | none | none |
//! | `mlp.shared_expert_gate` | `ffn_gate_inp_shexp` | none | none |
//! | `ple.ple_embedding.ngram_embedding` (128 shards) | `per_layer_token_embd` | shards concatenated by index | rows read on demand |
//! | `ple.{key,value}_proj` | `blk.N.ple_{key,value}` | none | none |
//! | `ple.norm_{key,query,conv}` | `blk.N.ple_norm_{key,query,conv}` | `w + 1` | `g − 1` |
//! | `ple.conv1d` | `blk.N.ple_conv1d` | squeezed to `[C·H, K]` | none |
//! | `ple_embedding.{layer_multipliers,ngram_heads_*}` | `qwen4exp.ple.*` keys | moved to metadata | checked against the hasher |
//!
//! "Tiled" is llama.cpp's broadcast order for the 32 DeltaNet value heads over 16
//! key heads (see [`super::qwen35_gguf`]); every regrouping is a permutation of
//! whole Q8_0 rows or of whole 32-wide column blocks, so it is exact on the
//! quantised bytes.
//!
//! Storage. Dense projections stay in their Q8_0 blocks in memory
//! ([`HostQ8Linear`], fp32 activations); BF16/F32 tensors are widened to f32.
//! Routed experts (about 33 GB of Q8_0) are never resident: each selected expert's
//! gate, up and down rows are read from the file when it runs (the page cache does
//! the caching). The 11 GB IQ4_NL PLE table is read 16 rows per token.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tritium_format::{GgufError, GgufFile, GgufValue, TensorInfo, read_gguf_prefix};
use tritium_spec::TernaryBackend;

use super::qwen4_moe::{
    Qwen4ExpertStore, Qwen4MoeLayer, Qwen4MoeMixer, Qwen4MoeTextRunner, Qwen4MoeWeights,
    Qwen4Q8Embedding, qwen4_mixer_config,
};
use super::qwen35_gguf::HeadTiling;
use crate::error::NnError;
use crate::layers::{
    DenseLinear, ExpertStore, HostQ8Linear, IQ4_NL_BLOCK_BYTES, Projection, Q8_0_BLOCK,
    Q8_0_BLOCK_BYTES, Qwen4HyperConnection, Qwen4MoeRouter, Qwen4Ple, Qwen4PleEmbeddingTable,
    Qwen4PleWeights, Qwen4SparseMoe, Qwen35DeltaNet, Qwen35DeltaNetWeights, Qwen35FullAttention,
    Qwen35FullAttentionWeights, SwiGluMlp, dequantize_bf16, dequantize_iq4_nl, iq4_nl_row_bytes,
    q8_0_row_bytes,
};
use crate::qwen4_moe_config::{Qwen4MoeCheckpointConfig, Qwen4MoeLayerType, Qwen4MoeTextConfig};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_IQ4_NL: u32 = 20;
const GGML_TYPE_BF16: u32 = 30;
const ARCH: &str = "qwen4exp";

/// What a Qwen4 GGUF load bound.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Qwen4MoeGgufLoadReceipt {
    /// GGUF split files read.
    pub splits: usize,
    /// Tensors bound (the QSA indexer tensors are not).
    pub tensors_bound: usize,
    /// Tensors present but unused (indexer, MTP).
    pub tensors_unused: Vec<String>,
    /// Resident bytes of the Q8_0 projections and embedding.
    pub resident_q8_bytes: usize,
    /// Resident f32 values of the BF16/F32 tensors.
    pub resident_f32_values: usize,
}

/// A Qwen4-MoE language model loaded from llama.cpp's `qwen4exp` GGUF splits.
#[allow(missing_debug_implementations)]
pub struct Qwen4MoeGgufLanguageModel {
    config: Qwen4MoeCheckpointConfig,
    runner: Qwen4MoeTextRunner,
    receipt: Qwen4MoeGgufLoadReceipt,
}

impl Qwen4MoeGgufLanguageModel {
    /// Load from every split of the GGUF (any order) and the checkpoint's
    /// `config.json`. GGUF architecture keys are checked against the config.
    ///
    /// # Errors
    /// [`NnError::MissingConfig`] for a bad config or a config/GGUF mismatch,
    /// [`NnError::MissingTensor`] for an absent or mistyped tensor, and
    /// [`NnError::Backend`] for an unreadable file.
    pub fn load(
        splits: &[PathBuf],
        config_json: &str,
        backend: Box<dyn TernaryBackend>,
    ) -> Result<Self, NnError> {
        Self::load_with(splits, config_json, backend, false)
    }

    /// [`Self::load`], optionally rounding every Q8_0 projection's activations to
    /// Q8_0 blocks as llama.cpp does ([`HostQ8Linear::with_q8_activations`]). That
    /// mode is a diagnostic for attributing disagreement with llama.cpp to its
    /// activation rounding; the default fp32 activations are the reference function.
    ///
    /// # Errors
    /// As [`Self::load`].
    pub fn load_with(
        splits: &[PathBuf],
        config_json: &str,
        backend: Box<dyn TernaryBackend>,
        q8_activations: bool,
    ) -> Result<Self, NnError> {
        let config = Qwen4MoeCheckpointConfig::from_hf_config(config_json)?;
        let mut source = Qwen4GgufSource::open(splits, &config.text)?;
        source.q8_activations = q8_activations;
        let (weights, receipt) = source.build(&config.text)?;
        let runner = Qwen4MoeTextRunner::new(&config.text, weights, backend)?;
        Ok(Self {
            config,
            runner,
            receipt,
        })
    }

    /// The split files next to `first` (`…-00001-of-0000N.gguf`), using the
    /// `split.count` key of the first split.
    ///
    /// # Errors
    /// [`NnError::Backend`] when `first` cannot be read or is not named like a
    /// first split.
    pub fn split_paths(first: &Path) -> Result<Vec<PathBuf>, NnError> {
        let header = read_header(first)?;
        let count = header
            .get_metadata("split.count")
            .and_then(GgufValue::as_u64)
            .unwrap_or(1);
        if count <= 1 {
            return Ok(vec![first.to_path_buf()]);
        }
        let name = first
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| NnError::Backend(format!("{} has no file name", first.display())))?;
        let marker = format!("-00001-of-{count:05}");
        if !name.contains(&marker) {
            return Err(NnError::Backend(format!(
                "{name} is not the first of {count} splits"
            )));
        }
        Ok((1..=count)
            .map(|index| {
                first.with_file_name(name.replace(&marker, &format!("-{index:05}-of-{count:05}")))
            })
            .collect())
    }

    /// Validated checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen4MoeCheckpointConfig {
        &self.config
    }

    /// The host runner.
    #[must_use]
    pub const fn runner(&self) -> &Qwen4MoeTextRunner {
        &self.runner
    }

    /// What the load bound.
    #[must_use]
    pub const fn receipt(&self) -> &Qwen4MoeGgufLoadReceipt {
        &self.receipt
    }
}

fn read_header(path: &Path) -> Result<GgufFile, NnError> {
    let io = |error: std::io::Error| NnError::Backend(format!("{}: {error}", path.display()));
    let file = File::open(path).map_err(io)?;
    let file_len = file.metadata().map_err(io)?.len();
    let mut prefix_len = 64u64 << 20;
    loop {
        let len = prefix_len.min(file_len);
        let mut prefix = vec![
            0u8;
            usize::try_from(len).map_err(|_| {
                NnError::Backend("GGUF header prefix does not fit in memory".into())
            })?
        ];
        read_exact_at(&file, &mut prefix, 0).map_err(io)?;
        match read_gguf_prefix(&prefix, file_len) {
            Ok(header) => return Ok(header),
            Err(GgufError::Truncated) if len < file_len => prefix_len *= 4,
            Err(error) => {
                return Err(NnError::Backend(format!(
                    "{}: GGUF: {error}",
                    path.display()
                )));
            }
        }
    }
}

/// Fills `buf` from `file` at `offset` without moving a shared cursor, so
/// concurrent expert reads through one handle never race.
#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

/// Windows has no `read_exact_at`; `seek_read` is the positioned read, and it may
/// return short, so loop until `buf` is full.
#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                buf = &mut std::mem::take(&mut buf)[read..];
                offset += read as u64;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// One tensor's location: its file and absolute byte offset.
#[derive(Clone)]
struct Located {
    file: Arc<File>,
    start: u64,
    info: TensorInfo,
}

impl Located {
    fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>, NnError> {
        let mut out = vec![0u8; len];
        read_exact_at(&self.file, &mut out, self.start + offset)
            .map_err(|error| NnError::Backend(format!("read {}: {error}", self.info.name)))?;
        Ok(out)
    }
}

/// Bytes of a tensor of `type_id` with ggml dims `dims`.
fn payload_bytes(type_id: u32, dims: &[u64]) -> Option<u64> {
    let count: u64 = dims.iter().product();
    let row = *dims.first()?;
    match type_id {
        GGML_TYPE_F32 => Some(count * 4),
        GGML_TYPE_BF16 => Some(count * 2),
        GGML_TYPE_Q8_0 if row % 32 == 0 => Some(count / 32 * 34),
        GGML_TYPE_IQ4_NL if row % 32 == 0 => Some(count / 32 * IQ4_NL_BLOCK_BYTES as u64),
        _ => None,
    }
}

struct Qwen4GgufSource {
    meta: GgufFile,
    tensors: BTreeMap<String, Located>,
    tiling: HeadTiling,
    value_head_dim: usize,
    key_width: usize,
    splits: usize,
    resident_q8_bytes: std::cell::Cell<usize>,
    resident_f32_values: std::cell::Cell<usize>,
    bound: std::cell::RefCell<std::collections::BTreeSet<String>>,
    q8_activations: bool,
}

impl Qwen4GgufSource {
    fn open(splits: &[PathBuf], text: &Qwen4MoeTextConfig) -> Result<Self, NnError> {
        if splits.is_empty() {
            return Err(NnError::Backend("no GGUF split files given".into()));
        }
        let mut meta = None;
        let mut tensors = BTreeMap::new();
        for path in splits {
            let header = read_header(path)?;
            let io =
                |error: std::io::Error| NnError::Backend(format!("{}: {error}", path.display()));
            let file = Arc::new(File::open(path).map_err(io)?);
            let file_len = file.metadata().map_err(io)?.len();
            for info in &header.tensors {
                let bytes = payload_bytes(info.ggml_type, &info.dims).ok_or_else(|| {
                    NnError::MissingTensor(format!(
                        "{} has unsupported ggml type {} or shape {:?}",
                        info.name, info.ggml_type, info.dims
                    ))
                })?;
                let start = header.tensor_data_offset + info.offset;
                if start + bytes > file_len {
                    return Err(NnError::Backend(format!(
                        "{} runs past the end of {} (is the download complete?)",
                        info.name,
                        path.display()
                    )));
                }
                let located = Located {
                    file: Arc::clone(&file),
                    start,
                    info: info.clone(),
                };
                if tensors.insert(info.name.clone(), located).is_some() {
                    return Err(NnError::Backend(format!(
                        "{} appears in more than one split",
                        info.name
                    )));
                }
            }
            let is_first = header
                .get_metadata("split.no")
                .and_then(GgufValue::as_u64)
                .unwrap_or(0)
                == 0;
            if is_first {
                meta = Some(header);
            }
        }
        let meta =
            meta.ok_or_else(|| NnError::Backend("first GGUF split (split.no 0) missing".into()))?;
        if let Some(count) = meta.get_metadata("split.count").and_then(GgufValue::as_u64)
            && count != splits.len() as u64
        {
            return Err(NnError::Backend(format!(
                "GGUF declares {count} splits, {} given",
                splits.len()
            )));
        }
        let dn = &text.delta_net;
        let source = Self {
            meta,
            tensors,
            tiling: HeadTiling {
                key_heads: dn.num_key_heads as usize,
                values_per_key: (dn.num_value_heads / dn.num_key_heads) as usize,
            },
            value_head_dim: dn.value_head_dim as usize,
            key_width: (dn.num_key_heads * dn.key_head_dim) as usize,
            splits: splits.len(),
            resident_q8_bytes: 0.into(),
            resident_f32_values: 0.into(),
            bound: Default::default(),
            q8_activations: false,
        };
        source.check_architecture(text)?;
        Ok(source)
    }

    fn meta_u64(&self, key: &str) -> Result<u64, NnError> {
        self.meta
            .get_metadata(&format!("{ARCH}.{key}"))
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| {
                NnError::MissingConfig(format!("GGUF key {ARCH}.{key} absent or not integral"))
            })
    }

    fn meta_array(&self, key: &str) -> Result<&[GgufValue], NnError> {
        self.meta
            .get_metadata(&format!("{ARCH}.{key}"))
            .and_then(GgufValue::as_array)
            .ok_or_else(|| {
                NnError::MissingConfig(format!("GGUF key {ARCH}.{key} absent or not an array"))
            })
    }

    fn meta_ints(&self, key: &str) -> Result<Vec<i64>, NnError> {
        self.meta_array(key)?
            .iter()
            .map(|value| {
                value
                    .as_i64()
                    .or_else(|| value.as_u64().and_then(|v| i64::try_from(v).ok()))
                    .ok_or_else(|| {
                        NnError::MissingConfig(format!("GGUF {key} has a non-integer entry"))
                    })
            })
            .collect()
    }

    /// Every architecture key the GGUF carries must agree with the HF config.
    fn check_architecture(&self, text: &Qwen4MoeTextConfig) -> Result<(), NnError> {
        let arch = self
            .meta
            .get_metadata("general.architecture")
            .and_then(GgufValue::as_str);
        if arch != Some(ARCH) {
            return Err(NnError::MissingConfig(format!(
                "GGUF architecture {arch:?} is not {ARCH}"
            )));
        }
        let fa = &text.full_attention;
        let dn = &text.delta_net;
        let checks: [(&str, u64); 18] = [
            ("block_count", u64::from(text.num_hidden_layers)),
            ("embedding_length", u64::from(text.hidden_size)),
            ("attention.head_count", u64::from(fa.num_heads)),
            ("attention.head_count_kv", u64::from(fa.num_key_value_heads)),
            ("attention.key_length", u64::from(fa.head_dim)),
            ("attention.value_length", u64::from(fa.head_dim)),
            ("expert_count", u64::from(text.moe.num_experts)),
            ("expert_used_count", u64::from(text.moe.num_experts_per_tok)),
            (
                "expert_feed_forward_length",
                u64::from(text.moe.moe_intermediate_size),
            ),
            (
                "expert_shared_feed_forward_length",
                u64::from(text.moe.shared_expert_intermediate_size),
            ),
            ("ssm.conv_kernel", u64::from(dn.conv_kernel_dim)),
            ("ssm.state_size", u64::from(dn.key_head_dim)),
            ("ssm.group_count", u64::from(dn.num_key_heads)),
            ("ssm.time_step_rank", u64::from(dn.num_value_heads)),
            (
                "ssm.inner_size",
                u64::from(dn.num_value_heads) * u64::from(dn.value_head_dim),
            ),
            ("rope.dimension_count", u64::from(text.rope.rotary_dim)),
            (
                "hyper_connection.count",
                u64::from(text.hyper_connection.hc_count),
            ),
            (
                "hyper_connection.low_rank",
                u64::from(text.hyper_connection.hc_lowrank),
            ),
        ];
        for (key, want) in checks {
            let got = self.meta_u64(key)?;
            if got != want {
                return Err(NnError::MissingConfig(format!(
                    "GGUF {ARCH}.{key} = {got} but config.json implies {want}"
                )));
            }
        }
        if dn.value_head_dim != dn.key_head_dim {
            return Err(NnError::MissingConfig(
                "llama.cpp's qwen4exp graph assumes equal DeltaNet key and value head widths"
                    .into(),
            ));
        }
        let recurrent = self.meta_array("attention.recurrent_layers")?;
        let layers_ok = recurrent.len() >= text.layer_types.len()
            && text.layer_types.iter().zip(recurrent).all(|(kind, flag)| {
                flag.as_bool() == Some(matches!(kind, Qwen4MoeLayerType::DeltaNet))
            });
        if !layers_ok {
            return Err(NnError::MissingConfig(
                "GGUF recurrent_layers disagrees with config layer_types".into(),
            ));
        }
        let eps = self
            .meta
            .get_metadata(&format!("{ARCH}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufValue::as_f64)
            .ok_or_else(|| NnError::MissingConfig("GGUF rms epsilon absent".into()))?;
        if (eps - text.rms_norm_eps).abs() > 1e-12 {
            return Err(NnError::MissingConfig(format!(
                "GGUF rms epsilon {eps} disagrees with config {}",
                text.rms_norm_eps
            )));
        }
        let theta = self
            .meta
            .get_metadata(&format!("{ARCH}.rope.freq_base"))
            .and_then(GgufValue::as_f64)
            .ok_or_else(|| NnError::MissingConfig("GGUF rope.freq_base absent".into()))?;
        if (theta - text.rope.theta).abs() > 1e-3 * text.rope.theta {
            return Err(NnError::MissingConfig(format!(
                "GGUF rope.freq_base {theta} disagrees with config {}",
                text.rope.theta
            )));
        }
        let sections = self.meta_ints("rope.dimension_sections")?;
        let want: Vec<i64> = text
            .rope
            .mrope_section
            .iter()
            .map(|&s| i64::from(s))
            .collect();
        if sections.get(..3) != Some(&want[..]) {
            return Err(NnError::MissingConfig(format!(
                "GGUF rope sections {sections:?} disagree with config {want:?}"
            )));
        }
        let top_k = self.meta_u64("attention.indexer.top_k")?;
        if top_k != u64::from(text.indexer.budget) {
            return Err(NnError::MissingConfig(format!(
                "GGUF indexer top_k {top_k} disagrees with config budget {}",
                text.indexer.budget
            )));
        }
        if let Some(ple) = &text.ple {
            let layers = self.meta_ints("ple.layers")?;
            let want: Vec<i64> = ple.layer_ids.iter().map(|&id| i64::from(id) - 1).collect();
            if layers != want {
                return Err(NnError::MissingConfig(format!(
                    "GGUF ple.layers {layers:?} (zero-based) disagree with config ple_layer_ids {:?} (one-based)",
                    ple.layer_ids
                )));
            }
            for (key, want) in [
                ("ple.ngram_size", u64::from(ple.ngram_size)),
                ("ple.heads_per_ngram", u64::from(ple.heads_per_ngram)),
                ("ple.conv_kernel", u64::from(ple.conv_kernel_size)),
                ("ple.eos_token_id", u64::from(ple.eos_token_id)),
                (
                    "embedding_length_per_layer_input",
                    u64::from(ple.head_dim()),
                ),
            ] {
                let got = self.meta_u64(key)?;
                if got != want {
                    return Err(NnError::MissingConfig(format!(
                        "GGUF {ARCH}.{key} = {got} but config.json implies {want}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn get(&self, name: &str) -> Result<&Located, NnError> {
        let located = self
            .tensors
            .get(name)
            .ok_or_else(|| NnError::MissingTensor(format!("GGUF tensor {name}")))?;
        self.bound.borrow_mut().insert(name.to_owned());
        Ok(located)
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Check ggml dims `[cols, rows]` (HF `[rows, cols]`).
    fn check_matrix(located: &Located, rows: usize, cols: usize) -> Result<(), NnError> {
        if located.info.dims != [cols as u64, rows as u64] {
            return Err(NnError::MissingTensor(format!(
                "{} has ggml dims {:?}, expected [{cols}, {rows}]",
                located.info.name, located.info.dims
            )));
        }
        Ok(())
    }

    /// A float tensor (F32 or BF16) of `len` values, widened to f32.
    fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>, NnError> {
        let located = self.get(name)?;
        let count = usize::try_from(
            located
                .info
                .element_count()
                .map_err(|error| NnError::Backend(error.to_string()))?,
        )
        .map_err(|_| NnError::Backend("element count overflows".into()))?;
        if count != len {
            return Err(NnError::MissingTensor(format!(
                "{name} has {count} values, expected {len}"
            )));
        }
        let mut out = vec![0.0f32; len];
        match located.info.ggml_type {
            GGML_TYPE_F32 => {
                let bytes = located.read(0, len * 4)?;
                for (value, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*b);
                }
            }
            GGML_TYPE_BF16 => dequantize_bf16(&located.read(0, len * 2)?, &mut out)?,
            other => {
                return Err(NnError::MissingTensor(format!(
                    "{name} has ggml type {other}, expected F32 or BF16"
                )));
            }
        }
        self.resident_f32_values
            .set(self.resident_f32_values.get() + len);
        Ok(out)
    }

    /// A zero-centred norm weight stored by the converter as `1 + w`.
    fn norm_minus_one(&self, name: &str, len: usize) -> Result<Vec<f32>, NnError> {
        Ok(self
            .floats(name, len)?
            .into_iter()
            .map(|g| g - 1.0)
            .collect())
    }

    /// Rows `row_range` of an `[rows, cols]` matrix as a projection: Q8_0 bytes
    /// stay quantised, F32/BF16 become an exact fp32 [`DenseLinear`]. `permute`
    /// rewrites the selected rows (as Q8_0 bytes or f32 values) before binding.
    fn projection_rows(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        row_range: core::ops::Range<usize>,
        permute: &dyn Fn(Rows) -> Rows,
    ) -> Result<Projection, NnError> {
        let located = self.get(name)?;
        Self::check_matrix(located, rows, cols)?;
        let n_out = row_range.len();
        match located.info.ggml_type {
            GGML_TYPE_Q8_0 => {
                let row_bytes = q8_0_row_bytes(cols)?;
                let bytes =
                    located.read((row_range.start * row_bytes) as u64, n_out * row_bytes)?;
                let Rows::Q8(bytes) = permute(Rows::Q8(bytes)) else {
                    unreachable!("permutations keep the encoding")
                };
                self.resident_q8_bytes
                    .set(self.resident_q8_bytes.get() + bytes.len());
                Ok(Projection::HostQ8(
                    HostQ8Linear::new(bytes, n_out, cols)?.with_q8_activations(self.q8_activations),
                ))
            }
            GGML_TYPE_F32 | GGML_TYPE_BF16 => {
                let all = self.floats(name, rows * cols)?;
                let values = all[row_range.start * cols..row_range.end * cols].to_vec();
                let Rows::F32(values) = permute(Rows::F32(values)) else {
                    unreachable!("permutations keep the encoding")
                };
                Ok(Projection::Dense(DenseLinear::new_exact(
                    values, n_out, cols,
                )?))
            }
            other => Err(NnError::MissingTensor(format!(
                "{name} has ggml type {other}, expected Q8_0, F32 or BF16"
            ))),
        }
    }

    fn projection(&self, name: &str, rows: usize, cols: usize) -> Result<Projection, NnError> {
        self.projection_rows(name, rows, cols, 0..rows, &|rows| rows)
    }

    /// Regroup whole tiled head blocks of `unit_rows` rows (`cols` wide).
    fn regroup_rows(&self, rows: Rows, unit_rows: usize, cols: usize) -> Rows {
        let tiling = self.tiling;
        match rows {
            Rows::Q8(bytes) => {
                let unit = unit_rows * cols / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
                Rows::Q8(tiling.regroup(&bytes, unit))
            }
            Rows::F32(values) => Rows::F32(tiling.regroup(&values, unit_rows * cols)),
        }
    }

    fn build(
        &self,
        text: &Qwen4MoeTextConfig,
    ) -> Result<(Qwen4MoeWeights, Qwen4MoeGgufLoadReceipt), NnError> {
        let hidden = text.hidden_size as usize;
        let vocab = text.vocab_size as usize;
        let hc = text.hyper_connection.hc_count as usize;
        let lowrank = text.hyper_connection.hc_lowrank as usize;
        let eps = text.rms_norm_eps as f32;
        let mixer_config = qwen4_mixer_config(text);

        let embedding = {
            let located = self.get("token_embd.weight")?;
            Self::check_matrix(located, vocab, hidden)?;
            if located.info.ggml_type != GGML_TYPE_Q8_0 {
                return Err(NnError::MissingTensor(format!(
                    "token_embd.weight has ggml type {}, expected Q8_0",
                    located.info.ggml_type
                )));
            }
            let bytes = located.read(0, vocab * q8_0_row_bytes(hidden)?)?;
            self.resident_q8_bytes
                .set(self.resident_q8_bytes.get() + bytes.len());
            Qwen4Q8Embedding::new(HostQ8Linear::new(bytes, vocab, hidden)?)
        };

        let mut layers = Vec::with_capacity(text.layer_types.len());
        for (index, kind) in text.layer_types.iter().enumerate() {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let ple = match &text.ple {
                Some(ple) if ple.ple_index_for_layer(index).is_some() => {
                    Some(self.ple(text, index)?)
                }
                _ => None,
            };
            let attn_hyper_connection = self.hyper_connection(text, &name("hc_attn"))?;
            let mixer = match kind {
                Qwen4MoeLayerType::DeltaNet => Qwen4MoeMixer::DeltaNet(Qwen35DeltaNet::new(
                    &mixer_config,
                    self.delta_net(text, index)?,
                )?),
                Qwen4MoeLayerType::IndexedAttention => Qwen4MoeMixer::Attention(
                    Qwen35FullAttention::new(&mixer_config, self.attention(text, index)?)?,
                ),
            };
            let mlp_hyper_connection = self.hyper_connection(text, &name("hc_ffn"))?;
            let moe = self.moe(text, index)?;
            layers.push(Qwen4MoeLayer {
                ple,
                attn_hyper_connection,
                mixer,
                mlp_hyper_connection,
                moe,
            });
        }

        let final_mixer = Qwen4HyperConnection::new_mixer(
            hc,
            hidden,
            lowrank,
            eps,
            self.norm_minus_one("output_hc_norm.weight", hc * hidden)?,
            self.projection("output_hc_down.weight", lowrank, hc * hidden)?,
            self.projection("output_hc_up.weight", hc * hidden, lowrank)?,
        )?;
        let lm_head = self.projection("output.weight", vocab, hidden)?;

        let bound = self.bound.borrow();
        let tensors_unused: Vec<String> = self
            .tensors
            .keys()
            .filter(|name| !bound.contains(*name))
            .cloned()
            .collect();
        if let Some(stray) = tensors_unused
            .iter()
            .find(|name| !name.contains(".indexer.") && !name.contains(".nextn"))
        {
            return Err(NnError::MissingTensor(format!(
                "GGUF tensor {stray} is not consumed by the Qwen4 host model"
            )));
        }
        let receipt = Qwen4MoeGgufLoadReceipt {
            splits: self.splits,
            tensors_bound: bound.len(),
            tensors_unused,
            resident_q8_bytes: self.resident_q8_bytes.get(),
            resident_f32_values: self.resident_f32_values.get(),
        };
        drop(bound);
        Ok((
            Qwen4MoeWeights {
                embedding: Box::new(embedding),
                layers,
                final_mixer,
                lm_head,
            },
            receipt,
        ))
    }

    /// `prefix` is `blk.N.hc_attn` or `blk.N.hc_ffn`.
    fn hyper_connection(
        &self,
        text: &Qwen4MoeTextConfig,
        prefix: &str,
    ) -> Result<Qwen4HyperConnection, NnError> {
        let hidden = text.hidden_size as usize;
        let hc = text.hyper_connection.hc_count as usize;
        let lowrank = text.hyper_connection.hc_lowrank as usize;
        let width = hc * hidden;
        let merged = format!("{prefix}_down_inject.weight");
        let (down, inject) = if self.has(&merged) {
            let rows = lowrank + hc;
            (
                self.projection_rows(&merged, rows, width, 0..lowrank, &|rows| rows)?,
                self.projection_rows(&merged, rows, width, lowrank..rows, &|rows| rows)?,
            )
        } else {
            (
                self.projection(&format!("{prefix}_down.weight"), lowrank, width)?,
                self.projection(&format!("{prefix}_inject.weight"), hc, width)?,
            )
        };
        Qwen4HyperConnection::new(
            hc,
            hidden,
            lowrank,
            text.rms_norm_eps as f32,
            self.norm_minus_one(&format!("{prefix}_norm.weight"), width)?,
            down,
            self.projection(&format!("{prefix}_up.weight"), width, lowrank)?,
            inject,
        )
    }

    fn delta_net(
        &self,
        text: &Qwen4MoeTextConfig,
        index: usize,
    ) -> Result<Qwen35DeltaNetWeights, NnError> {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        let dn = &text.delta_net;
        let hidden = text.hidden_size as usize;
        let value_heads = dn.num_value_heads as usize;
        let dv = self.value_head_dim;
        let value_width = value_heads * dv;
        let qkv_width = 2 * self.key_width + value_width;
        let kernel = dn.conv_kernel_dim as usize;

        // qkv: only the V rows are tiled; z: every row block is tiled.
        let key_rows = 2 * self.key_width;
        let regroup_qkv = |rows: Rows| -> Rows {
            match rows {
                Rows::Q8(bytes) => {
                    let split = key_rows * q8_0_row_bytes(hidden).unwrap_or(0);
                    let Rows::Q8(v) =
                        self.regroup_rows(Rows::Q8(bytes[split..].to_vec()), dv, hidden)
                    else {
                        unreachable!()
                    };
                    let mut out = bytes[..split].to_vec();
                    out.extend(v);
                    Rows::Q8(out)
                }
                Rows::F32(values) => {
                    let split = key_rows * hidden;
                    let Rows::F32(v) =
                        self.regroup_rows(Rows::F32(values[split..].to_vec()), dv, hidden)
                    else {
                        unreachable!()
                    };
                    let mut out = values[..split].to_vec();
                    out.extend(v);
                    Rows::F32(out)
                }
            }
        };
        let regroup_heads = |unit: usize| move |rows: Rows| self.regroup_rows(rows, unit, hidden);

        let (qkv, z) = if self.has(&name("attn_qkv_gate.weight")) {
            let merged = name("attn_qkv_gate.weight");
            let rows = qkv_width + value_width;
            (
                self.projection_rows(&merged, rows, hidden, 0..qkv_width, &regroup_qkv)?,
                self.projection_rows(&merged, rows, hidden, qkv_width..rows, &regroup_heads(dv))?,
            )
        } else {
            (
                self.projection_rows(
                    &name("attn_qkv.weight"),
                    qkv_width,
                    hidden,
                    0..qkv_width,
                    &regroup_qkv,
                )?,
                self.projection_rows(
                    &name("attn_gate.weight"),
                    value_width,
                    hidden,
                    0..value_width,
                    &regroup_heads(dv),
                )?,
            )
        };
        let (b, a) = if self.has(&name("ssm_beta_alpha.weight")) {
            let merged = name("ssm_beta_alpha.weight");
            let rows = 2 * value_heads;
            (
                self.projection_rows(&merged, rows, hidden, 0..value_heads, &regroup_heads(1))?,
                self.projection_rows(&merged, rows, hidden, value_heads..rows, &regroup_heads(1))?,
            )
        } else {
            (
                self.projection_rows(
                    &name("ssm_beta.weight"),
                    value_heads,
                    hidden,
                    0..value_heads,
                    &regroup_heads(1),
                )?,
                self.projection_rows(
                    &name("ssm_alpha.weight"),
                    value_heads,
                    hidden,
                    0..value_heads,
                    &regroup_heads(1),
                )?,
            )
        };
        if !dv.is_multiple_of(Q8_0_BLOCK) {
            return Err(NnError::Shape {
                expected: Q8_0_BLOCK,
                got: dv,
            });
        }
        // ssm_out: the input columns are tiled in head blocks of `dv` columns.
        let tiling = self.tiling;
        let out = self.projection_rows(
            &name("ssm_out.weight"),
            hidden,
            value_width,
            0..hidden,
            &|rows| match rows {
                Rows::Q8(bytes) => {
                    let row_bytes = value_width / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
                    let unit = dv / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
                    Rows::Q8(
                        bytes
                            .chunks_exact(row_bytes)
                            .flat_map(|row| tiling.regroup(row, unit))
                            .collect(),
                    )
                }
                Rows::F32(values) => Rows::F32(
                    values
                        .chunks_exact(value_width)
                        .flat_map(|row| tiling.regroup(row, dv))
                        .collect(),
                ),
            },
        )?;

        // conv1d: [channels][kernel]; only the V channels were tiled.
        let conv = self.floats(&name("ssm_conv1d.weight"), qkv_width * kernel)?;
        let split = key_rows * kernel;
        let mut conv_weight = conv[..split].to_vec();
        conv_weight.extend(self.tiling.regroup(&conv[split..], dv * kernel));

        let norm_weight = self.floats(&name("ssm_norm.weight"), dv)?;
        let dt_bias = self
            .tiling
            .regroup(&self.floats(&name("ssm_dt.bias"), value_heads)?, 1);
        let a_tiled = self.floats(&name("ssm_a"), value_heads)?;
        let a_log = a_tiled
            .iter()
            .map(|&a| {
                if a < 0.0 {
                    Ok((-a).ln())
                } else {
                    Err(NnError::Backend(format!(
                        "blk.{index}.ssm_a has a non-negative entry {a}"
                    )))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let a_log = self.tiling.regroup(&a_log, 1);
        Ok(Qwen35DeltaNetWeights::new(
            qkv,
            z,
            b,
            a,
            out,
            conv_weight,
            norm_weight,
            dt_bias,
            a_log,
        ))
    }

    fn attention(
        &self,
        text: &Qwen4MoeTextConfig,
        index: usize,
    ) -> Result<Qwen35FullAttentionWeights, NnError> {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        let fa = &text.full_attention;
        let hidden = text.hidden_size as usize;
        let head_dim = fa.head_dim as usize;
        let query_width = fa.num_heads as usize * head_dim;
        let kv_width = fa.num_key_value_heads as usize * head_dim;
        Ok(Qwen35FullAttentionWeights::new(
            self.projection(&name("attn_q.weight"), 2 * query_width, hidden)?,
            self.projection(&name("attn_k.weight"), kv_width, hidden)?,
            self.projection(&name("attn_v.weight"), kv_width, hidden)?,
            self.projection(&name("attn_output.weight"), hidden, query_width)?,
            self.norm_minus_one(&name("attn_q_norm.weight"), head_dim)?,
            self.norm_minus_one(&name("attn_k_norm.weight"), head_dim)?,
        ))
    }

    fn moe(
        &self,
        text: &Qwen4MoeTextConfig,
        index: usize,
    ) -> Result<Qwen4SparseMoe<Qwen4ExpertStore>, NnError> {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        let hidden = text.hidden_size as usize;
        let experts = text.moe.num_experts as usize;
        let inter = text.moe.moe_intermediate_size as usize;
        let shared = text.moe.shared_expert_intermediate_size as usize;
        let router = Qwen4MoeRouter::new(
            self.projection(&name("ffn_gate_inp.weight"), experts, hidden)?,
            text.moe.num_experts_per_tok as usize,
            text.moe.norm_topk_prob,
        )?;
        let store = Q8FileExperts::new(
            self.get(&name("ffn_gate_exps.weight"))?,
            self.get(&name("ffn_up_exps.weight"))?,
            self.get(&name("ffn_down_exps.weight"))?,
            experts,
            hidden,
            inter,
            self.q8_activations,
        )?;
        let shared_expert = SwiGluMlp::new(
            self.projection(&name("ffn_gate_shexp.weight"), shared, hidden)?,
            self.projection(&name("ffn_up_shexp.weight"), shared, hidden)?,
            self.projection(&name("ffn_down_shexp.weight"), hidden, shared)?,
        )?;
        let gate = {
            let values = self.floats(&name("ffn_gate_inp_shexp.weight"), hidden)?;
            Projection::Dense(DenseLinear::new_exact(values, 1, hidden)?)
        };
        Qwen4SparseMoe::new(router, Box::new(store), shared_expert, gate)
    }

    fn ple(&self, text: &Qwen4MoeTextConfig, index: usize) -> Result<Qwen4Ple, NnError> {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        let config = text
            .ple
            .as_ref()
            .ok_or_else(|| NnError::MissingConfig("config has no PLE".into()))?;
        let hidden = text.hidden_size as usize;
        let width = hidden * text.hyper_connection.hc_count as usize;
        let embed = config.embed_dim as usize;
        let kernel = config.conv_kernel_size as usize;
        let table = Iq4NlFileTable::new(self.get("per_layer_token_embd.weight")?)?;
        let weights = Qwen4PleWeights::new(
            self.projection(&name("ple_key.weight"), width, embed)?,
            self.projection(&name("ple_value.weight"), hidden, embed)?,
            self.norm_minus_one(&name("ple_norm_key.weight"), width)?,
            self.norm_minus_one(&name("ple_norm_query.weight"), width)?,
            self.norm_minus_one(&name("ple_norm_conv.weight"), width)?,
            self.floats(&name("ple_conv1d.weight"), width * kernel)?,
        );
        let ple = Qwen4Ple::new(text, index, Box::new(table), weights)?;
        // The hash constants live in metadata; they must be the ones the hasher derives.
        let hasher = ple.hasher();
        for (key, want) in [
            ("ple.layer_multipliers", hasher.multipliers()),
            ("ple.head_offsets", hasher.head_offsets()),
            ("ple.head_vocab_sizes", hasher.head_vocab_sizes()),
        ] {
            let got = self.meta_ints(key)?;
            if got != want {
                return Err(NnError::MissingConfig(format!(
                    "GGUF {ARCH}.{key} {got:?} disagrees with the reference hash constants {want:?}"
                )));
            }
        }
        Ok(ple)
    }
}

/// Bytes or values of a block of rows, permuted in place before binding.
enum Rows {
    Q8(Vec<u8>),
    F32(Vec<f32>),
}

/// Routed experts read from the GGUF on demand: for each run, the expert's
/// gate, up and down rows (contiguous Q8_0 slices) are read and contracted.
struct Q8FileExperts {
    gate: Located,
    up: Located,
    down: Located,
    experts: usize,
    hidden: usize,
    intermediate: usize,
    q8_activations: bool,
}

impl Q8FileExperts {
    fn new(
        gate: &Located,
        up: &Located,
        down: &Located,
        experts: usize,
        hidden: usize,
        intermediate: usize,
        q8_activations: bool,
    ) -> Result<Self, NnError> {
        let want = |located: &Located, dims: [usize; 3]| -> Result<(), NnError> {
            if located.info.ggml_type != GGML_TYPE_Q8_0
                || located.info.dims != dims.map(|d| d as u64)
            {
                return Err(NnError::MissingTensor(format!(
                    "{} is type {} dims {:?}, expected Q8_0 {dims:?}",
                    located.info.name, located.info.ggml_type, located.info.dims
                )));
            }
            Ok(())
        };
        want(gate, [hidden, intermediate, experts])?;
        want(up, [hidden, intermediate, experts])?;
        want(down, [intermediate, hidden, experts])?;
        Ok(Self {
            gate: gate.clone(),
            up: up.clone(),
            down: down.clone(),
            experts,
            hidden,
            intermediate,
            q8_activations,
        })
    }
}

impl ExpertStore for Q8FileExperts {
    fn num_experts(&self) -> usize {
        self.experts
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn intermediate(&self) -> usize {
        self.intermediate
    }

    fn run_expert(
        &self,
        _backend: &dyn TernaryBackend,
        expert: usize,
        x: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), NnError> {
        if expert >= self.experts {
            return Err(NnError::Shape {
                expected: self.experts,
                got: expert,
            });
        }
        let (h, i) = (self.hidden, self.intermediate);
        let up_bytes = i * q8_0_row_bytes(h)?;
        let down_bytes = h * q8_0_row_bytes(i)?;
        let q8 = self.q8_activations;
        let gate = HostQ8Linear::new(self.gate.read((expert * up_bytes) as u64, up_bytes)?, i, h)?
            .with_q8_activations(q8);
        let up = HostQ8Linear::new(self.up.read((expert * up_bytes) as u64, up_bytes)?, i, h)?
            .with_q8_activations(q8);
        let down = HostQ8Linear::new(
            self.down.read((expert * down_bytes) as u64, down_bytes)?,
            h,
            i,
        )?
        .with_q8_activations(q8);
        let mut g = vec![0.0f32; m * i];
        let mut u = vec![0.0f32; m * i];
        gate.forward(x, m, &mut g)?;
        up.forward(x, m, &mut u)?;
        for (gv, &uv) in g.iter_mut().zip(&u) {
            *gv = *gv / (1.0 + (-*gv).exp()) * uv;
        }
        down.forward(&g, m, out)
    }
}

/// The IQ4_NL PLE table, read row by row from the file.
struct Iq4NlFileTable {
    table: Located,
    rows: u64,
    row_dim: usize,
    row_bytes: usize,
}

impl Iq4NlFileTable {
    fn new(table: &Located) -> Result<Self, NnError> {
        let [row_dim, rows] = table.info.dims[..] else {
            return Err(NnError::MissingTensor(format!(
                "{} has dims {:?}, expected 2-D",
                table.info.name, table.info.dims
            )));
        };
        if table.info.ggml_type != GGML_TYPE_IQ4_NL {
            return Err(NnError::MissingTensor(format!(
                "{} has ggml type {}, expected IQ4_NL (20)",
                table.info.name, table.info.ggml_type
            )));
        }
        let row_dim = row_dim as usize;
        Ok(Self {
            table: table.clone(),
            rows,
            row_dim,
            row_bytes: iq4_nl_row_bytes(row_dim)?,
        })
    }
}

/// The IQ4_NL PLE table of a Qwen4 GGUF, read whole into memory (about 11.5 GB
/// for Qwen4-35B-A3B) so each token's 16 rows cost no disk reads. IQ4_NL is a
/// lossy re-quantization of the bf16 table: use it for speed, and the bf16
/// source table for reference agreement.
///
/// # Errors
/// Missing or mistyped table, or an unreadable GGUF.
pub fn qwen4_gguf_ple_table_in_memory(
    splits: &[PathBuf],
    config_json: &str,
) -> Result<Box<dyn Qwen4PleEmbeddingTable>, NnError> {
    let config = Qwen4MoeCheckpointConfig::from_hf_config(config_json)?;
    let source = Qwen4GgufSource::open(splits, &config.text)?;
    let file_table = Iq4NlFileTable::new(source.get("per_layer_token_embd.weight")?)?;
    let total = usize::try_from(file_table.rows)
        .ok()
        .and_then(|rows| rows.checked_mul(file_table.row_bytes))
        .ok_or_else(|| NnError::Backend("PLE table is too large for memory".into()))?;
    let mut bytes = vec![0u8; total];
    const CHUNK: usize = 256 << 20;
    for (index, chunk) in bytes.chunks_mut(CHUNK).enumerate() {
        read_exact_at(
            &file_table.table.file,
            chunk,
            file_table.table.start + (index * CHUNK) as u64,
        )
        .map_err(|error| NnError::Backend(format!("read the PLE table: {error}")))?;
    }
    Ok(Box::new(Iq4NlMemoryTable {
        bytes,
        rows: file_table.rows,
        row_dim: file_table.row_dim,
        row_bytes: file_table.row_bytes,
    }))
}

struct Iq4NlMemoryTable {
    bytes: Vec<u8>,
    rows: u64,
    row_dim: usize,
    row_bytes: usize,
}

impl Qwen4PleEmbeddingTable for Iq4NlMemoryTable {
    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_dim(&self) -> usize {
        self.row_dim
    }

    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), NnError> {
        if out.len() != rows.len() * self.row_dim {
            return Err(NnError::Shape {
                expected: rows.len() * self.row_dim,
                got: out.len(),
            });
        }
        for (&row, slot) in rows.iter().zip(out.chunks_exact_mut(self.row_dim)) {
            if row >= self.rows {
                return Err(NnError::Shape {
                    expected: usize::try_from(self.rows).unwrap_or(usize::MAX),
                    got: usize::try_from(row).unwrap_or(usize::MAX),
                });
            }
            let start = row as usize * self.row_bytes;
            dequantize_iq4_nl(&self.bytes[start..start + self.row_bytes], slot)?;
        }
        Ok(())
    }
}

impl Qwen4PleEmbeddingTable for Iq4NlFileTable {
    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_dim(&self) -> usize {
        self.row_dim
    }

    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), NnError> {
        if out.len() != rows.len() * self.row_dim {
            return Err(NnError::Shape {
                expected: rows.len() * self.row_dim,
                got: out.len(),
            });
        }
        for (&row, slot) in rows.iter().zip(out.chunks_exact_mut(self.row_dim)) {
            if row >= self.rows {
                return Err(NnError::Shape {
                    expected: usize::try_from(self.rows).unwrap_or(usize::MAX),
                    got: usize::try_from(row).unwrap_or(usize::MAX),
                });
            }
            let bytes = self
                .table
                .read(row * self.row_bytes as u64, self.row_bytes)?;
            dequantize_iq4_nl(&bytes, slot)?;
        }
        Ok(())
    }
}
