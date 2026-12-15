use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tritium_nn::{
    GgufBpeTokenizer, HfJsonTokenizer, ModelConfig, Qwen4TernaryCheckpoint, Tokenizer,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Location {
    pub path: PathBuf,
    pub source: Option<PathBuf>,
    pub ple_int8: Option<PathBuf>,
}

fn registry() -> Result<PathBuf> {
    let root = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|p| PathBuf::from(p).join(".config"))
                .filter(|p| p.is_absolute())
        })
        .ok_or_else(|| Error::invalid("set HOME or XDG_CONFIG_HOME to an absolute path"))?;
    Ok(root.join("tritium/models"))
}

fn alias_file(name: &str) -> Result<PathBuf> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_:.".contains(&b))
        || matches!(name, "." | "..")
    {
        return Err(Error::invalid(
            "expected a model alias or an existing local path",
        ));
    }
    Ok(registry()?.join(format!("{name}.json")))
}

pub fn list_models() -> Result<Vec<String>> {
    let mut names = Vec::new();
    let files = match fs::read_dir(registry()?) {
        Ok(files) => files,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(names),
        Err(e) => return Err(e.into()),
    };
    for item in files {
        let path = item?.path();
        if path.extension().is_some_and(|x| x == "json")
            && let Some(name) = path.file_stem().and_then(|n| n.to_str())
        {
            names.push(name.to_string());
        }
    }
    names.sort();
    Ok(names)
}

/// Only forget the registration. The referenced weights remain user-owned.
pub fn remove(name: &str) -> Result<()> {
    fs::remove_file(alias_file(name)?)?;
    Ok(())
}

pub(crate) fn read(path: &Path, max: u64) -> Result<Vec<u8>> {
    let f = fs::File::open(path).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
    let meta = f.metadata()?;
    if !meta.is_file() || meta.len() > max {
        return Err(Error::invalid(format!(
            "expected a regular file of at most {max} bytes: {}",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    f.take(max + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != meta.len() {
        return Err(Error::invalid("file changed during read"));
    }
    Ok(bytes)
}

fn select(path: &Path) -> Result<PathBuf> {
    let path = path.canonicalize()?;
    if path.is_file() {
        return Ok(path);
    }
    let mut candidates = Vec::new();
    if path.join("tritium-ternary.json").is_file() {
        candidates.push(path.clone())
    }
    for file in fs::read_dir(&path)? {
        let p = file?.path();
        if p.extension().is_some_and(|v| v == "gguf") && p.is_file() {
            candidates.push(p)
        }
    }
    if candidates.len() != 1 {
        return Err(Error::invalid(
            "expected exactly one BitNet GGUF or Qwen4 tritium-ternary.json in directory. Pass an explicit checkpoint path",
        ));
    }
    Ok(candidates.remove(0).canonicalize()?)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ModelInfo {
    pub location: Location,
    pub architecture: String,
    pub format: String,
    pub layers: u32,
    pub context_limit: usize,
    pub checkpoint_bytes: u64,
    pub embedding_bytes: u64,
    pub stop_ids: Vec<u32>,
    pub cuda_required: bool,
    pub greedy_only: bool,
    /// Local file identity for session reuse. Independent of release provenance.
    pub local_id: String,
}

fn files(loc: &Location, layers: u32) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    if let Some(source) = &loc.source {
        for file in ["tritium-ternary.json", "preserved.safetensors"] {
            paths.push(loc.path.join(file))
        }
        for i in 0..layers {
            paths.push(loc.path.join(format!("layer-{i:02}.safetensors")))
        }
        for file in [
            "config.json",
            "generation_config.json",
            "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/chat_template.jinja",
        ] {
            paths.push(source.join(file))
        }
        if let Some(dir) = &loc.ple_int8 {
            paths.push(dir.join("ple-int8.json"));
            paths.push(dir.join("ple-int8.safetensors"));
        } else if loc.path.join("ple-t2.safetensors").try_exists()? {
            paths.push(loc.path.join("ple-t2.safetensors"));
        } else {
            for file in fs::read_dir(source)? {
                let p = file?.path();
                if p.extension().is_some_and(|x| x == "safetensors") {
                    paths.push(p)
                }
            }
        }
    } else {
        paths.push(loc.path.clone())
    }
    paths.sort();
    Ok(paths)
}

fn fingerprint(loc: &Location, layers: u32) -> Result<String> {
    let paths = files(loc, layers)?;
    let mut hash = blake3::Hasher::new_derive_key("tritium local model file stamp v1");
    for path in paths {
        let meta = fs::metadata(&path)?;
        hash.update(&serde_json::to_vec(&path)?);
        hash.update(&meta.len().to_le_bytes());
        hash.update(
            &meta
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
                .to_le_bytes(),
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            for n in [
                meta.dev(),
                meta.ino(),
                meta.ctime() as u64,
                meta.ctime_nsec() as u64,
            ] {
                hash.update(&n.to_le_bytes());
            }
        }
    }
    Ok(hash.finalize().to_hex().to_string())
}

#[derive(Debug)]
pub struct Artifact {
    pub(crate) info: ModelInfo,
    pub(crate) data: Data,
}

pub(crate) enum Data {
    BitNet(Box<tritium_format::GgufFile>, GgufBpeTokenizer),
    Qwen(
        Box<Qwen4TernaryCheckpoint>,
        HfJsonTokenizer,
        Box<dyn tritium_nn::Qwen4PleEmbeddingTable>,
    ),
}

impl std::fmt::Debug for Data {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("metadata")
    }
}

impl Artifact {
    /// Resolve an existing path first. Otherwise consult the local alias directory.
    pub fn open(input: impl AsRef<Path>) -> Result<Self> {
        let path = input.as_ref();
        if path.try_exists()? {
            return Self::local(path, None, None);
        }
        let name = path
            .to_str()
            .ok_or_else(|| Error::invalid("invalid alias"))?;
        let file = alias_file(name)?;
        if !file.try_exists()? {
            return Err(Error::invalid(format!(
                "unknown model {name:?}. Use tritium add or pass a local path"
            )));
        }
        let entry: Location = serde_json::from_slice(&read(&file, 65536)?)?;
        Self::local(
            &entry.path,
            entry.source.as_deref(),
            entry.ple_int8.as_deref(),
        )
    }

    pub fn local(path: &Path, source: Option<&Path>, ple_int8: Option<&Path>) -> Result<Self> {
        let path = select(path)?;
        let loc = Location {
            path,
            source: source.map(fs::canonicalize).transpose()?,
            ple_int8: ple_int8.map(fs::canonicalize).transpose()?,
        };
        if loc.path.is_dir() {
            return Self::qwen(loc);
        }
        if source.is_some() || ple_int8.is_some() {
            return Err(Error::invalid(
                "source and PLE overrides require a Qwen4 checkpoint",
            ));
        }
        let file = fs::File::open(&loc.path)?;
        let size = file.metadata()?.len();
        let mut prefix = Vec::new();
        file.take(32 << 20).read_to_end(&mut prefix)?;
        let gguf = tritium_format::read_gguf_prefix(&prefix, size)
            .map_err(|e| Error::invalid(format!("BitNet GGUF header (32 MiB limit): {e}")))?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        if !gguf
            .tensors
            .iter()
            .any(|t| t.ggml_type == tritium_format::GGML_TYPE_I2_S)
        {
            return Err(Error::invalid("expected BitNet I2_S weights"));
        }
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        let info = ModelInfo {
            local_id: fingerprint(&loc, cfg.n_layers)?,
            location: loc,
            architecture: cfg.arch,
            format: "GGUF I2_S".into(),
            layers: cfg.n_layers,
            context_limit: cfg.n_ctx as usize,
            checkpoint_bytes: size,
            embedding_bytes: 0,
            stop_ids: tokenizer.eos_ids(),
            cuda_required: false,
            greedy_only: false,
        };
        Ok(Self {
            info,
            data: Data::BitNet(Box::new(gguf), tokenizer),
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// Stream all local payloads into a reproducible BLAKE3 digest.
    /// An externally supplied digest is needed to verify provenance.
    pub fn verify(&self, expected: Option<&str>) -> Result<String> {
        let mut hash = blake3::Hasher::new_derive_key("tritium local artifact inventory v1");
        let location = &self.info.location;
        let mut inventory = files(location, self.info.layers)?;
        inventory.sort_by_key(|p| p.file_name().map(|s| s.to_owned()));
        for path in inventory {
            let mut file = fs::File::open(&path)?;
            let metadata = file.metadata()?;
            if !metadata.is_file() {
                return Err(Error::invalid("expected ordinary model file"));
            }
            if location.source.is_some() {
                let name = path
                    .file_name()
                    .ok_or_else(|| Error::invalid("invalid asset path"))?
                    .as_encoded_bytes();
                hash.update(&(name.len() as u64).to_le_bytes());
                hash.update(name);
            }
            hash.update(&metadata.len().to_le_bytes());
            if std::io::copy(&mut file, &mut hash)? != metadata.len() {
                return Err(Error::invalid("model file length changed"));
            }
        }
        if fingerprint(location, self.info.layers)? != self.info.local_id {
            return Err(Error::invalid("model files changed during verification"));
        }
        let digest = hash.finalize().to_hex().to_string();
        if expected.is_some_and(|e| e != digest) {
            return Err(Error::invalid("model content digest mismatch"));
        }
        Ok(digest)
    }

    pub fn register(&self, name: &str) -> Result<()> {
        let dest = alias_file(name)?;
        if Path::new(name).try_exists()? {
            return Err(Error::invalid(
                "alias conflicts with an existing local path",
            ));
        }
        fs::create_dir_all(registry()?)?;
        let temp = dest.with_extension(format!("{}.tmp", std::process::id()));
        let mut f = fs::File::create_new(&temp)?;
        let result = (|| -> Result<()> {
            f.write_all(&serde_json::to_vec(&self.info.location)?)?;
            f.sync_all()?;
            fs::hard_link(&temp, &dest)?;
            Ok(())
        })();
        drop(f);
        fs::remove_file(temp)?;
        result
    }

    fn qwen(mut loc: Location) -> Result<Self> {
        use tritium_nn::{
            Qwen4PleEmbeddingTable, Qwen4PleInt8Residency, Qwen4PleInt8Table, Qwen4PleNgramHasher,
        };
        let manifest = loc.path.join("tritium-ternary.json");
        let data: serde_json::Value = serde_json::from_slice(&read(&manifest, 4 << 20)?)?;
        let checkpoint = Qwen4TernaryCheckpoint::open(&loc.path, loc.source.as_deref())?;
        let source = checkpoint.source().canonicalize()?;
        loc.source = Some(source.clone());
        let cfg = checkpoint.text();
        if cfg.num_hidden_layers != 40
            || cfg.vocab_size != 248320
            || cfg.hidden_size != 2048
            || cfg.moe.num_experts != 256
            || cfg.moe.num_experts_per_tok != 8
            || cfg.moe.moe_intermediate_size != 512
            || cfg.moe.shared_expert_intermediate_size != 512
            || data["layers_written"].as_u64() != Some(40)
            || data["extensions"].as_array().is_some_and(|ext| {
                ext.iter().any(|v| {
                    v != tritium_nn::QWEN4_Q8_EXTENSION
                        && v != tritium_nn::QWEN4_PLE_T2_EXTENSION
                        && v != tritium_nn::QWEN4_PLE_T2_B3_EXTENSION
                })
            })
            || (0..40).any(|i| checkpoint.layer_planes(i) != 2)
        {
            return Err(Error::invalid(
                "expected a complete Qwen4-35B-A3B two-plane checkpoint (40 layers)",
            ));
        }
        let dir = source.join("tokenizer-compat");
        let tok = HfJsonTokenizer::from_chat_files(&dir, cfg.vocab_size as usize)?;
        let preview = tok
            .render_chat_prompt_with_options(
                &[("user", "Hello")],
                tritium_nn::ChatRenderOptions::default().with_thinking(false),
                1 << 20,
            )?
            .ok_or_else(|| Error::invalid("Qwen4 source chat template missing"))?;
        if tok.encode(&preview)?.is_empty() {
            return Err(Error::invalid("empty Qwen4 chat prompt"));
        }
        let generation: serde_json::Value =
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
            return Err(Error::invalid(
                "Qwen4 stop IDs disagree with the tokenizer or vocabulary",
            ));
        }
        let ple = cfg
            .ple
            .as_ref()
            .ok_or_else(|| Error::invalid("Qwen4 PLE configuration missing"))?;
        if ple.layer_ids.len() != 1 || ple.layer_ids[0] == 0 {
            return Err(Error::invalid("expected one Qwen4 PLE layer"));
        }
        let b3 = data["extensions"].as_array().is_some_and(|ext| {
            ext.iter()
                .any(|v| v == tritium_nn::QWEN4_PLE_T2_B3_EXTENSION)
        });
        let t2 = b3
            || data["extensions"]
                .as_array()
                .is_some_and(|ext| ext.iter().any(|v| v == tritium_nn::QWEN4_PLE_T2_EXTENSION));
        let table: Box<dyn Qwen4PleEmbeddingTable> = if let Some(dir) = &loc.ple_int8 {
            if t2 {
                return Err(Error::invalid(
                    "cannot override a T2 checkpoint with an INT8 table",
                ));
            }
            let metadata: serde_json::Value =
                serde_json::from_slice(&read(&dir.join("ple-int8.json"), 1 << 20)?)?;
            if metadata["file"] != "ple-int8.safetensors"
                || metadata["layer"].as_u64() != Some(u64::from(ple.layer_ids[0] - 1))
            {
                return Err(Error::invalid("invalid Qwen4 INT8 PLE file or layer"));
            }
            Box::new(Qwen4PleInt8Table::open(dir, Qwen4PleInt8Residency::File)?)
        } else {
            Box::new(checkpoint.ple_table(ple.layer_ids[0] as usize - 1, 0)?)
        };
        let hasher = Qwen4PleNgramHasher::new(ple, cfg.vocab_size, 0)?;
        if table.rows() != hasher.padded_rows() || table.row_dim() != ple.head_dim() as usize {
            return Err(Error::invalid("PLE table geometry mismatch"));
        }
        let embedding_bytes = table.rows()
            * if b3 {
                56
            } else if t2 {
                68
            } else if loc.ple_int8.is_some() {
                table.row_dim() as u64 + 2
            } else {
                table.row_dim() as u64 * 2
            };
        let mut checkpoint_bytes =
            manifest.metadata()?.len() + loc.path.join("preserved.safetensors").metadata()?.len();
        for index in 0..cfg.num_hidden_layers {
            checkpoint_bytes += loc
                .path
                .join(format!("layer-{index:02}.safetensors"))
                .metadata()?
                .len();
        }
        let mixed = data["extensions"]
            .as_array()
            .is_some_and(|ext| ext.iter().any(|v| v == tritium_nn::QWEN4_Q8_EXTENSION));
        let info = ModelInfo {
            local_id: fingerprint(&loc, cfg.num_hidden_layers)?,
            location: loc,
            architecture: "Qwen4-35B-A3B".into(),
            format: match (mixed, t2) {
                (true, true) if b3 => "P2 + Q8 + T2/B3",
                (false, true) if b3 => "P2 + T2/B3",
                (true, true) => "P2 + Q8 + T2",
                (false, true) => "P2 + T2",
                (true, false) => "P2 + Q8",
                (false, false) => "P2",
            }
            .into(),
            layers: cfg.num_hidden_layers,
            context_limit: 2048
                .min(cfg.indexer.budget as usize)
                .min(cfg.max_position_embeddings as usize),
            checkpoint_bytes,
            embedding_bytes,
            stop_ids,
            cuda_required: true,
            greedy_only: true,
        };
        Ok(Self {
            info,
            data: Data::Qwen(Box::new(checkpoint), tok, table),
        })
    }
}
