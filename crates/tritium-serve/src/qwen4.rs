//! Qwen4-35B-A3B ternary serving, shared by every Tritium front end.
//!
//! [`open`] checks a two-plane checkpoint and opens what the resident loader
//! needs: the checkpoint headers, the source tokenizer and chat template, the
//! PLE n-gram table and the stop ids. With the `qwen4-cuda` feature,
//! [`Qwen4Resident`] loads it onto a CUDA device and implements
//! [`Generator`](crate::Generator).
//!
//! The `tritium-serve` binary (`--source <dir>`) and `tritium-ai` (`tritium
//! serve`, `tritium run`, Python) both use this module, so one engine serves
//! Qwen4 (ADR 0200). The HTTP route that fronts it is the greedy-only route
//! selected by [`ServeConfig::qwen4_greedy`](crate::ServeConfig).

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;
use tritium_nn::{HfJsonTokenizer, Qwen4PleEmbeddingTable, Qwen4TernaryCheckpoint};

#[cfg(feature = "qwen4-cuda")]
mod resident;
#[cfg(feature = "qwen4-cuda")]
pub use resident::Qwen4Resident;

/// Why a Qwen4 checkpoint could not be opened or loaded.
#[derive(Debug)]
#[non_exhaustive]
pub enum Qwen4Error {
    /// The checkpoint, its source assets or the load request is invalid.
    Invalid(String),
    /// A file could not be read.
    Io(std::io::Error),
    /// A manifest or config is not valid JSON of the expected shape.
    Json(serde_json::Error),
    /// The model library refused the checkpoint or failed to load it.
    Model(tritium_nn::NnError),
    /// The CUDA backend could not be initialised.
    BackendInit(String),
    /// The device has less free memory than the loader requires.
    InsufficientMemory(String),
}

impl Qwen4Error {
    fn invalid(reason: impl Into<String>) -> Self {
        Self::Invalid(reason.into())
    }
}

impl fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(e) | Self::BackendInit(e) | Self::InsufficientMemory(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
            Self::Model(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Qwen4Error {}

impl From<std::io::Error> for Qwen4Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for Qwen4Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<tritium_nn::NnError> for Qwen4Error {
    fn from(e: tritium_nn::NnError) -> Self {
        Self::Model(e)
    }
}

/// A Qwen4-35B-A3B checkpoint opened and checked for serving.
#[non_exhaustive]
pub struct Qwen4Assets {
    /// The checkpoint, with every safetensors header opened.
    pub checkpoint: Box<Qwen4TernaryCheckpoint>,
    /// The source tokenizer, bound to the source chat template.
    pub tokenizer: HfJsonTokenizer,
    /// The PLE n-gram table, read from disk row by row.
    pub table: Box<dyn Qwen4PleEmbeddingTable>,
    /// The canonical source checkpoint directory.
    pub source: PathBuf,
    /// The stop ids of `generation_config.json`.
    pub stop_ids: Vec<u32>,
    /// The weight-encoding label, as `--identify` reports `quant`.
    pub quant: &'static str,
    /// Decoder layers.
    pub layers: u32,
    /// The longest context the resident path serves.
    pub context_limit: usize,
    /// Bytes of the checkpoint files the resident executor uploads.
    pub checkpoint_bytes: u64,
    /// Bytes of the PLE table, as stored.
    pub embedding_bytes: u64,
}

impl fmt::Debug for Qwen4Assets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Assets")
            .field("source", &self.source)
            .field("stop_ids", &self.stop_ids)
            .field("quant", &self.quant)
            .field("layers", &self.layers)
            .field("context_limit", &self.context_limit)
            .field("checkpoint_bytes", &self.checkpoint_bytes)
            .field("embedding_bytes", &self.embedding_bytes)
            .finish_non_exhaustive()
    }
}

/// Read a whole regular file of at most `max` bytes.
pub(crate) fn read(path: &Path, max: u64) -> Result<Vec<u8>, Qwen4Error> {
    let f = std::fs::File::open(path)
        .map_err(|e| Qwen4Error::invalid(format!("{}: {e}", path.display())))?;
    let meta = f.metadata()?;
    if !meta.is_file() || meta.len() > max {
        return Err(Qwen4Error::invalid(format!(
            "expected a regular file of at most {max} bytes: {}",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    f.take(max + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != meta.len() {
        return Err(Qwen4Error::invalid("file changed during read"));
    }
    Ok(bytes)
}

/// Open the Qwen4-35B-A3B checkpoint directory `dir` for serving.
///
/// `source` overrides the original source checkpoint the manifest names;
/// `ple_int8` selects a file-backed INT8 PLE table directory instead of the
/// checkpoint's own table. Reads manifests, configs, tokenizer files and
/// safetensors headers; tensor payloads are left to the loader.
///
/// # Errors
/// A checkpoint that is not the complete two-plane flagship, source assets
/// that disagree with it, or an unreadable file.
pub fn open(
    dir: &Path,
    source: Option<&Path>,
    ple_int8: Option<&Path>,
) -> Result<Qwen4Assets, Qwen4Error> {
    use tritium_nn::{
        Qwen4PleInt8Residency, Qwen4PleInt8Table, Qwen4PleNgramHasher, Tokenizer as _,
    };
    let manifest = dir.join("tritium-ternary.json");
    let data: Value = serde_json::from_slice(&read(&manifest, 4 << 20)?)?;
    let checkpoint = Qwen4TernaryCheckpoint::open(dir, source)?;
    let source = checkpoint.source().canonicalize()?;
    let cfg = checkpoint.text();
    if !crate::identify::qwen4_is_flagship(&checkpoint, &data) {
        return Err(Qwen4Error::invalid(
            "expected a complete Qwen4-35B-A3B two-plane checkpoint (40 layers)",
        ));
    }
    let tok = HfJsonTokenizer::from_chat_files(
        &source.join("tokenizer-compat"),
        cfg.vocab_size as usize,
    )?;
    let preview = tok
        .render_chat_prompt_with_options(
            &[("user", "Hello")],
            tritium_nn::ChatRenderOptions::default().with_thinking(false),
            1 << 20,
        )?
        .ok_or_else(|| Qwen4Error::invalid("Qwen4 source chat template missing"))?;
    if tok.encode(&preview)?.is_empty() {
        return Err(Qwen4Error::invalid("empty Qwen4 chat prompt"));
    }
    let generation: Value =
        serde_json::from_slice(&read(&source.join("generation_config.json"), 1 << 20)?)?;
    let stop_ids: Vec<u32> = serde_json::from_value(generation["eos_token_id"].clone())?;
    if !stop_ids.contains(&tok.eos())
        || !stop_ids.contains(&cfg.eos_token_id)
        || !stop_ids.contains(&248046)
        || !stop_ids.contains(&248044)
        || stop_ids.iter().any(|&id| id >= cfg.vocab_size)
        || stop_ids.len() != 2
        || stop_ids[0] == stop_ids[1]
    {
        return Err(Qwen4Error::invalid(
            "Qwen4 stop IDs disagree with the tokenizer or vocabulary",
        ));
    }
    let ple = cfg
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4Error::invalid("Qwen4 PLE configuration missing"))?;
    if ple.layer_ids.len() != 1 || ple.layer_ids[0] == 0 {
        return Err(Qwen4Error::invalid("expected one Qwen4 PLE layer"));
    }
    let b3 = data["extensions"].as_array().is_some_and(|ext| {
        ext.iter()
            .any(|v| v == tritium_nn::QWEN4_PLE_T2_B3_EXTENSION)
    });
    let t2 = b3
        || data["extensions"]
            .as_array()
            .is_some_and(|ext| ext.iter().any(|v| v == tritium_nn::QWEN4_PLE_T2_EXTENSION));
    let table: Box<dyn Qwen4PleEmbeddingTable> = if let Some(dir) = ple_int8 {
        if t2 {
            return Err(Qwen4Error::invalid(
                "cannot override a T2 checkpoint with an INT8 table",
            ));
        }
        let metadata: Value = serde_json::from_slice(&read(&dir.join("ple-int8.json"), 1 << 20)?)?;
        if metadata["file"] != "ple-int8.safetensors"
            || metadata["layer"].as_u64() != Some(u64::from(ple.layer_ids[0] - 1))
        {
            return Err(Qwen4Error::invalid("invalid Qwen4 INT8 PLE file or layer"));
        }
        Box::new(Qwen4PleInt8Table::open(dir, Qwen4PleInt8Residency::File)?)
    } else {
        Box::new(checkpoint.ple_table(ple.layer_ids[0] as usize - 1, 0)?)
    };
    let hasher = Qwen4PleNgramHasher::new(ple, cfg.vocab_size, 0)?;
    if table.rows() != hasher.padded_rows() || table.row_dim() != ple.head_dim() as usize {
        return Err(Qwen4Error::invalid("PLE table geometry mismatch"));
    }
    let embedding_bytes = table.rows()
        * if b3 {
            56
        } else if t2 {
            68
        } else if ple_int8.is_some() {
            table.row_dim() as u64 + 2
        } else {
            table.row_dim() as u64 * 2
        };
    let mut checkpoint_bytes =
        manifest.metadata()?.len() + dir.join("preserved.safetensors").metadata()?.len();
    for index in 0..cfg.num_hidden_layers {
        checkpoint_bytes += dir
            .join(format!("layer-{index:02}.safetensors"))
            .metadata()?
            .len();
    }
    let layers = cfg.num_hidden_layers;
    let context_limit = crate::identify::qwen4_served_context(cfg);
    Ok(Qwen4Assets {
        checkpoint: Box::new(checkpoint),
        tokenizer: tok,
        table,
        source,
        stop_ids,
        quant: crate::identify::qwen4_quant_label(&data),
        layers,
        context_limit,
        checkpoint_bytes,
        embedding_bytes,
    })
}

#[cfg(test)]
mod adaptive_candidate {
    use super::*;

    // Preserve the public refusal until device and profile qualification.
    #[test]
    #[ignore = "requires the 64-expert Qwen4 study and its local base"]
    fn check_adaptive_serving_boundary() {
        let study = std::env::var("TRITIUM_ADAPTIVE_STUDY").unwrap();
        let model = std::env::var("TRITIUM_STUDY_BASE").unwrap();
        let root = Path::new(&study);
        let base = open(Path::new(&model), None, None).unwrap();
        let candidate = Qwen4TernaryCheckpoint::open(root, None).unwrap();
        assert_eq!(candidate.source().canonicalize().unwrap(), base.source);
        assert_eq!(candidate.text().num_hidden_layers, base.layers);
        assert_eq!(
            candidate.text().vocab_size,
            base.checkpoint.text().vocab_size
        );
        let mut extra_bytes = 0;
        for i in 0..40 {
            assert_eq!(candidate.layer_planes(i), base.checkpoint.layer_planes(i));
            let expected = match i {
                11 => 2,
                23 => 62,
                _ => 0,
            };
            let extra = candidate.expert_extra_planes(i).unwrap();
            assert_eq!(candidate.extra_plane_experts(i).len(), expected);
            if expected == 0 {
                assert!(extra.is_none());
                let name = format!("layer-{i:02}.safetensors");
                assert_eq!(
                    root.join(&name).canonicalize().unwrap(),
                    Path::new(&model).join(&name).canonicalize().unwrap()
                );
            } else {
                let e = extra.unwrap();
                assert_eq!(e.slots.len(), expected);
                extra_bytes += 4 * e.slots.expert_count();
                for v in [e.gate_up, e.down] {
                    extra_bytes += v.trits_d2.len() + 2 * v.scales.len();
                }
            }
        }
        assert_eq!(extra_bytes, 53_479_424);
        assert!(
            matches!(open(root,None,None),Err(Qwen4Error::Invalid(msg)) if msg.contains("two-plane checkpoint"))
        );
    }

    #[cfg(feature = "qwen4-cuda")]
    #[test]
    #[ignore = "requires an idle CUDA device and the validated adaptive Qwen4 study"]
    fn adaptive_candidate_cancel_and_replay() {
        use crate::{GenRequest, Generator, Sampling};
        use tritium_nn::Tokenizer;
        check_adaptive_serving_boundary();
        for name in ["TRITIUM_QWEN4_PREPACK", "TRITIUM_QWEN4_MTP_PROFILE"] {
            assert!(
                std::env::var_os(name).is_none(),
                "cannot reuse a uniform execution image or MTP profile"
            );
        }
        let study = std::env::var("TRITIUM_ADAPTIVE_STUDY").unwrap();
        let model = std::env::var("TRITIUM_STUDY_BASE").unwrap();
        let assets = open(Path::new(&model), None, None).unwrap();
        let candidate = Qwen4TernaryCheckpoint::open(Path::new(&study), None).unwrap();
        let prompt = assets
            .tokenizer
            .render_chat_prompt_with_options(
                &[("user", "Hello")],
                tritium_nn::ChatRenderOptions::default().with_thinking(false),
                1 << 20,
            )
            .unwrap()
            .unwrap();
        let request = GenRequest {
            prompt_tokens: assets.tokenizer.encode(&prompt).unwrap(),
            max_new: 12,
            sampling: Sampling::Greedy,
            stop_eos: true,
            logprobs: None,
        };
        let mut generator = Qwen4Resident::load(
            Box::new(candidate),
            assets.table,
            0,
            256,
            assets.stop_ids,
            assets.tokenizer.eos(),
        )
        .unwrap();
        let mut collect = |stop: bool| {
            let mut steps = Vec::new();
            generator
                .generate(&request, &mut |step| {
                    steps.push((step.token, step.finish_reason));
                    !stop
                })
                .unwrap();
            steps
        };
        let first = collect(false);
        assert!(first.len() > 1 && first.last().unwrap().1.is_some());
        assert_eq!(collect(true), first[..1]);
        assert_eq!(collect(false), first);
    }
}
