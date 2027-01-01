//! Qwen4-35B-A3B ternary PTQ checkpoint (format
//! `tritium.qwen4-ternary-ptq-safetensors-v2`) and its device-resident executor.
//!
//! **Checkpoint.** A directory with `tritium-ternary.json` (the manifest), one
//! `layer-NN.safetensors` per decoder layer and `preserved.safetensors`
//! (`embed_tokens`, `lm_head`, `hyper_connection_mixer`). Every ternary linear
//! `<name>.weight` is stored as `<name>.weight.trits_d2 [P, rows, cols/4]` and
//! `<name>.weight.scales [P, rows, cols/128]` (the routed experts drop the
//! `.weight`: `mlp.experts.gate_up_proj.trits_d2 [P, E, 2I, H]`); see
//! [`tritium_format::multiplane_d2`] for the code and the dequantization
//! (`w = sum_p scale_p * trit_p`, f32 in plane order). Every other tensor is bf16
//! under its Hugging Face name. By default the PLE table comes from the bf16
//! source shards. With `ple-t2-v1` (ADR 0195), the checkpoint supplies packed
//! rows instead. Both use the source config and hashing constants.
//!
//! **Q8_0 extension** (`"extensions": ["q8_0-linears"]`, written by
//! `scripts/qwen4-q8-mixers.py`). The linears the manifest lists in
//! `q8_0_linears` (the mixer projections and the shared expert) are stored as
//! `<name>.weight.q8_0` (I8 `[rows, cols]`) and `<name>.weight.q8_0_scales` (F16
//! `[rows, cols / 32]`): ggml Q8_0 made by round-to-nearest from the bf16
//! weights, `w = q * d`. [`Qwen4TernaryCheckpoint::linear`] reads either kind.
//!
//! **Expert extra planes extension** (`"extensions": ["expert-extra-planes"]`,
//! written by `scripts/qwen4-ptq.py calibrate --extra-plane-experts`). Selected
//! routed experts of a layer carry `X` more ternary planes than the layer's stack:
//! `mlp.experts.extra_plane_slots` (I32 `[E]`, expert -> slot or `-1`) and
//! `mlp.experts.{gate_up_proj,down_proj}.extra_plane.{trits_d2,scales}`
//! (`[X, n, rows, cols / 4]` / `[X, n, rows, cols / 128]`, one entry per slot),
//! listed by the manifest's `expert_extra_planes`
//! (`{"planes": X, "experts_by_layer": [[e, ...], ...]}`). Such an expert's
//! weight is its stack planes then its slot's, as one `P + X`-plane tensor; see
//! [`tritium_format::expert_extra_planes`]. [`Qwen4TernaryCheckpoint::expert_extra_planes`]
//! reads them and [`Qwen4TernaryCheckpoint::dequantize_linear`] dequantizes a
//! stack with them. The resident executor loads the stack and its extra planes as
//! one ragged B3 tensor (those experts' rows carry `P + X` plane-tiles per tile),
//! which the grouped expert GEMVs of decode and batched prefill run unchanged.
//!
//! **Low-rank correction extension** (`"extensions": ["lowrank-correction"]`,
//! written by `scripts/qwen4-ptq.py calibrate --lowrank-rank R`): a corrected
//! linear gains `<name>.lowrank_u` / `.lowrank_v` (bf16 `[rows, r]` / `[r, cols]`)
//! and computes `y = W_hat x + U (V x)`; see [`Qwen4LowRankCorrection`] and
//! [`Qwen4TernaryCheckpoint::lowrank`]. On a routed-expert stack with extra
//! planes, `W_hat` is the stack with each expert's extra planes folded in (what
//! [`Qwen4TernaryCheckpoint::dequantize_linear`] returns), and the correction
//! comes after them.
//!
//! **Rotation extension** (`"extensions": ["hadamard-rotation"]`, written by
//! `tritium.torch.qwen4_rotation`; see [`crate::Qwen4InputRotation`]). A linear whose
//! manifest entry carries a `rotation` record stores the planes of `W R^T`
//! (`R = H_block D`, orthogonal) and runs on `R x`;
//! [`Qwen4TernaryCheckpoint::rotation`] gives its rotation and
//! [`Qwen4TernaryCheckpoint::input_basis_weights`] the folded weight `W`.
//!
//! **Composition.** The extensions combine. A linear's weight in the input
//! basis is `W = unrotate(stack planes, then any expert extra planes) + U V`:
//! the extra planes are planes of the same `W R^T` as their stack (no rotation
//! record of their own), and `U` / `V` act on the unrotated input. A Q8_0
//! linear carries neither a rotation nor extra planes.
//!
//! **Resident form** (`--features cuda`, [`Qwen4TernaryResident`]). Ternary
//! linears become SALT V2 B3 tensors with all `P` planes per tile (3.5 bits per
//! weight at P = 2). Each layer's routed experts and its shared expert are packed
//! into one stacked tensor per projection, the shared expert last, so a single
//! grouped GEMV runs all nine. bf16 tensors stay bf16 on the device. The token
//! embedding and the PLE table stay on the host: per token the host gathers one
//! embedding row and the 16 hashed PLE rows (4 KiB each way) and the device does
//! the rest.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::bf16;
use serde_json::Value;
use tritium_format::expert_extra_planes::{
    EXPERT_EXTRA_PLANES_EXTENSION, EXTRA_PLANE_SLOTS_TENSOR, EXTRA_PLANE_SUFFIX, ExpertSlotMap,
    ExpertStackShape, dequantize_expert_stack,
};
use tritium_format::multiplane_d2::{MultiplaneD2Shape, dequantize_d2_planes};

use super::qwen4_rotation::{QWEN4_ROTATION_EXTENSION, Qwen4InputRotation, manifest_rotations};
use crate::error::NnError;
use crate::layers::{Qwen4PleEmbeddingTable, Qwen4PleNgramHasher};
use crate::qwen4_moe_config::{Qwen4MoeCheckpointConfig, Qwen4MoeTextConfig};

/// The manifest `format` this loader reads.
pub const QWEN4_TERNARY_FORMAT: &str = "tritium.qwen4-ternary-ptq-safetensors-v2";

/// The manifest extension for Q8_0 linears.
pub const QWEN4_Q8_EXTENSION: &str = "q8_0-linears";

/// The manifest extension for per-expert extra planes.
pub const QWEN4_EXPERT_EXTRA_PLANES_EXTENSION: &str = EXPERT_EXTRA_PLANES_EXTENSION;

/// The routed-expert projections that may carry extra planes.
const EXPERT_STEMS: [&str; 2] = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"];

/// The manifest extension declaring trained bf16 tensors (router, norms,
/// hyper-connections) that differ from the source checkpoint. Every bf16 tensor
/// is read from the layer files already, so the extension changes nothing here;
/// it tells readers that take dense tensors from the source to take these from
/// the layer files instead (`scripts/qwen4-distill.py`).
pub const QWEN4_DISTILLED_DENSE_EXTENSION: &str = "distilled-dense";

/// Columns per Q8_0 scale.
const Q8_BLOCK: usize = 32;

#[cfg(feature = "cuda")]
mod adaptive;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use adaptive::Qwen4MtpPolicy;
mod lowrank;
mod ple_t2;
mod prepack;
pub use lowrank::{QWEN4_LOWRANK_EXTENSION, QWEN4_LOWRANK_MAX_RANK, Qwen4LowRankCorrection};
pub use ple_t2::{QWEN4_PLE_T2_B3_EXTENSION, QWEN4_PLE_T2_EXTENSION};

/// Fills `buf` from `file` at `offset` without moving a shared cursor.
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

fn io_error(path: &Path, error: impl std::fmt::Display) -> NnError {
    NnError::Backend(format!("{}: {error}", path.display()))
}

fn missing(name: &str) -> NnError {
    NnError::MissingTensor(name.to_owned())
}

/// One tensor in a safetensors file.
#[derive(Clone, Debug)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    len: u64,
}

/// A safetensors file's header, read once; tensors are read by position.
#[derive(Debug)]
struct SafetensorsFile {
    path: PathBuf,
    file: File,
    data_start: u64,
    entries: HashMap<String, Entry>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self, NnError> {
        let file = File::open(path).map_err(|error| io_error(path, error))?;
        let mut size = [0u8; 8];
        read_exact_at(&file, &mut size, 0).map_err(|error| io_error(path, error))?;
        let header_len = u64::from_le_bytes(size);
        if header_len > 256 << 20 {
            return Err(io_error(path, "safetensors header is implausibly large"));
        }
        let mut header = vec![0u8; header_len as usize];
        read_exact_at(&file, &mut header, 8).map_err(|error| io_error(path, error))?;
        let header: Value =
            serde_json::from_slice(&header).map_err(|error| io_error(path, error))?;
        let object = header
            .as_object()
            .ok_or_else(|| io_error(path, "safetensors header is not an object"))?;
        let data_start = 8 + header_len;
        let mut entries = HashMap::with_capacity(object.len());
        for (name, value) in object {
            if name == "__metadata__" {
                continue;
            }
            let bad = || io_error(path, format!("malformed header entry {name}"));
            let dtype = value["dtype"].as_str().ok_or_else(bad)?.to_owned();
            let shape = value["shape"]
                .as_array()
                .ok_or_else(bad)?
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(bad)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let offsets = value["data_offsets"].as_array().ok_or_else(bad)?;
            let (begin, end) = match offsets.as_slice() {
                [begin, end] => (
                    begin.as_u64().ok_or_else(bad)?,
                    end.as_u64().ok_or_else(bad)?,
                ),
                _ => return Err(bad()),
            };
            if end < begin {
                return Err(bad());
            }
            entries.insert(
                name.clone(),
                Entry {
                    dtype,
                    shape,
                    start: data_start.checked_add(begin).ok_or_else(bad)?,
                    len: end - begin,
                },
            );
        }
        Ok(Self {
            path: path.to_owned(),
            file,
            data_start,
            entries,
        })
    }

    fn entry(&self, name: &str) -> Result<&Entry, NnError> {
        self.entries.get(name).ok_or_else(|| missing(name))
    }

    fn read_range(&self, entry: &Entry, offset: u64, len: usize) -> Result<Vec<u8>, NnError> {
        if offset + len as u64 > entry.len {
            return Err(io_error(&self.path, "read past a tensor's end"));
        }
        let mut out = vec![0u8; len];
        read_exact_at(&self.file, &mut out, entry.start + offset)
            .map_err(|error| io_error(&self.path, error))?;
        Ok(out)
    }

    /// The raw bytes of `name`, checking dtype and shape.
    fn bytes(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<Vec<u8>, NnError> {
        let entry = self.entry(name)?;
        if entry.dtype != dtype || entry.shape != shape {
            return Err(NnError::MissingTensor(format!(
                "{name} is {} {:?}, expected {dtype} {shape:?}",
                entry.dtype, entry.shape
            )));
        }
        let len = usize::try_from(entry.len).map_err(|_| missing(name))?;
        self.read_range(entry, 0, len)
    }

    fn u16s(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<Vec<u16>, NnError> {
        Ok(self
            .bytes(name, dtype, shape)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect())
    }

    /// A bf16 tensor's bits.
    fn bf16_bits(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>, NnError> {
        self.u16s(name, "BF16", shape)
    }

    /// A bf16 tensor widened to f32.
    fn bf16_f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, NnError> {
        Ok(self
            .bf16_bits(name, shape)?
            .into_iter()
            .map(|bits| bf16::from_bits(bits).to_f32())
            .collect())
    }

    fn i64s(&self, name: &str, shape: &[usize]) -> Result<Vec<i64>, NnError> {
        Ok(self
            .bytes(name, "I64", shape)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| i64::from_le_bytes(*word))
            .collect())
    }
}

/// A multi-plane D2 ternary tensor read from the checkpoint.
#[derive(Clone, Debug)]
pub struct Qwen4TernaryTensor {
    /// Planes and matrix geometry (`rows` counts every expert's rows for a
    /// stacked expert tensor).
    pub shape: MultiplaneD2Shape,
    /// `[P, rows, cols / 4]` D2 codes.
    pub trits_d2: Vec<u8>,
    /// `[P, rows, cols / 128]` f16 scale bits.
    pub scales: Vec<u16>,
}

impl Qwen4TernaryTensor {
    /// Dense f32 weights `[rows, cols]`.
    ///
    /// # Errors
    /// A malformed code.
    pub fn dequantize(&self) -> Result<Vec<f32>, NnError> {
        dequantize_d2_planes(self.shape, &self.trits_d2, &self.scales)
            .map_err(|error| NnError::Backend(error.to_string()))
    }
}

/// A linear stored as Q8_0: int8 codes and an f16 scale per 32 columns.
#[derive(Clone, Debug)]
pub struct Qwen4Q8Tensor {
    /// Output rows.
    pub rows: usize,
    /// Input columns (a multiple of 32).
    pub cols: usize,
    /// `[rows, cols]` int8 codes.
    pub codes: Vec<i8>,
    /// `[rows, cols / 32]` f16 scale bits.
    pub scales: Vec<u16>,
}

impl Qwen4Q8Tensor {
    /// Dense f32 weights `[rows, cols]`: `code * f32(scale)`.
    #[must_use]
    pub fn dequantize(&self) -> Vec<f32> {
        self.codes
            .as_chunks::<Q8_BLOCK>()
            .0
            .iter()
            .zip(&self.scales)
            .flat_map(|(block, &scale)| {
                let d = half::f16::from_bits(scale).to_f32();
                block.iter().map(move |&code| f32::from(code) * d)
            })
            .collect()
    }

    /// The codes as raw bytes (two's complement), for upload.
    #[must_use]
    pub fn code_bytes(&self) -> Vec<u8> {
        self.codes
            .iter()
            .map(|&code| code.cast_unsigned())
            .collect()
    }
}

/// A linear of the checkpoint: ternary planes or (the Q8_0 extension) int8.
#[derive(Clone, Debug)]
pub enum Qwen4Linear {
    /// Multi-plane D2 ternary.
    Ternary(Qwen4TernaryTensor),
    /// Q8_0.
    Q8(Qwen4Q8Tensor),
}

impl Qwen4Linear {
    /// Dense f32 weights `[rows, cols]`.
    ///
    /// # Errors
    /// A malformed ternary code.
    pub fn dequantize(&self) -> Result<Vec<f32>, NnError> {
        match self {
            Self::Ternary(tensor) => tensor.dequantize(),
            Self::Q8(tensor) => Ok(tensor.dequantize()),
        }
    }
}

/// One layer's routed-expert extra planes (the `expert-extra-planes`
/// extension): the expert -> slot map and, per projection, the `X` extra planes
/// of the expert in each slot.
#[derive(Clone, Debug)]
pub struct Qwen4ExpertExtraPlanes {
    /// Which experts have extra planes, and in which slot.
    pub slots: ExpertSlotMap,
    /// `[X, n * 2I, H]`: slot `s`'s gate rows then up rows at rows
    /// `s * 2I ..`.
    pub gate_up: Qwen4TernaryTensor,
    /// `[X, n * H, I]`.
    pub down: Qwen4TernaryTensor,
}

impl Qwen4ExpertExtraPlanes {
    /// The extra planes of routed-expert projection `stem`
    /// (`mlp.experts.gate_up_proj` or `mlp.experts.down_proj`).
    #[must_use]
    pub fn projection(&self, stem: &str) -> Option<&Qwen4TernaryTensor> {
        match stem {
            "mlp.experts.gate_up_proj" => Some(&self.gate_up),
            "mlp.experts.down_proj" => Some(&self.down),
            _ => None,
        }
    }

    /// The geometry of the stack `base` with the extra planes `extra` of the
    /// same projection.
    ///
    /// # Errors
    /// Planes or widths that do not combine.
    pub fn stack_shape(
        &self,
        base: &Qwen4TernaryTensor,
        extra: &Qwen4TernaryTensor,
    ) -> Result<ExpertStackShape, NnError> {
        let experts = self.slots.expert_count();
        if experts == 0
            || !base.shape.rows.is_multiple_of(experts)
            || extra.shape.cols != base.shape.cols
            || extra.shape.rows != self.slots.len() * (base.shape.rows / experts)
        {
            return Err(NnError::MissingTensor(format!(
                "extra planes {:?} do not fit the expert stack {:?} of {experts} experts",
                extra.shape, base.shape
            )));
        }
        ExpertStackShape::new(
            experts,
            base.shape.rows / experts,
            base.shape.cols,
            base.shape.planes,
            extra.shape.planes,
        )
        .map_err(|error| NnError::Backend(error.to_string()))
    }

    /// Dense f32 weights `[E * rows, cols]` of the stack `base` with these extra
    /// planes (each expert with a slot at its `P + X` planes, f32 in plane order).
    ///
    /// # Errors
    /// As [`Self::stack_shape`], or a malformed code.
    pub fn dequantize_stack(
        &self,
        base: &Qwen4TernaryTensor,
        extra: &Qwen4TernaryTensor,
    ) -> Result<Vec<f32>, NnError> {
        let stack = self.stack_shape(base, extra)?;
        dequantize_expert_stack(
            stack,
            &self.slots,
            (&base.trits_d2, &base.scales),
            (&extra.trits_d2, &extra.scales),
        )
        .map_err(|error| NnError::Backend(error.to_string()))
    }
}

/// The manifest's `expert_extra_planes`, validated against the layer plane counts.
#[derive(Debug, Clone)]
struct ExtraPlanesManifest {
    planes: usize,
    experts_by_layer: Vec<Vec<u32>>,
}

impl ExtraPlanesManifest {
    /// Parse `manifest["expert_extra_planes"]` when the extension is declared;
    /// refuse the key without the extension.
    fn parse(
        manifest: &Value,
        declared: bool,
        planes_by_layer: &[usize],
        experts: usize,
    ) -> Result<Option<Self>, NnError> {
        let spec = &manifest["expert_extra_planes"];
        if !declared {
            if !spec.is_null() {
                return Err(NnError::MissingConfig(format!(
                    "manifest has expert_extra_planes without the {QWEN4_EXPERT_EXTRA_PLANES_EXTENSION} \
                     extension"
                )));
            }
            return Ok(None);
        }
        let bad =
            |what: &str| NnError::MissingConfig(format!("manifest expert_extra_planes: {what}"));
        let planes = spec["planes"]
            .as_u64()
            .filter(|planes| (1..=2).contains(planes))
            .ok_or_else(|| bad("planes must be 1 or 2"))? as usize;
        let by_layer = spec["experts_by_layer"]
            .as_array()
            .filter(|list| list.len() == planes_by_layer.len())
            .ok_or_else(|| bad("experts_by_layer must list every layer"))?;
        let mut experts_by_layer = Vec::with_capacity(by_layer.len());
        for (layer, list) in by_layer.iter().enumerate() {
            let ids = list
                .as_array()
                .ok_or_else(|| bad("experts_by_layer entries must be lists"))?
                .iter()
                .map(|id| {
                    id.as_u64()
                        .filter(|&id| (id as usize) < experts)
                        .and_then(|id| u32::try_from(id).ok())
                        .ok_or_else(|| bad("expert ids must be below the expert count"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if ids.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(bad("expert lists must be strictly ascending"));
            }
            if !ids.is_empty() && planes_by_layer[layer] + planes > 3 {
                return Err(bad(&format!(
                    "layer {layer} has {} planes; with {planes} extra that exceeds 3",
                    planes_by_layer[layer]
                )));
            }
            experts_by_layer.push(ids);
        }
        Ok(Some(Self {
            planes,
            experts_by_layer,
        }))
    }
}

/// An opened ternary PTQ checkpoint.
#[derive(Debug)]
pub struct Qwen4TernaryCheckpoint {
    dir: PathBuf,
    source: PathBuf,
    config: Qwen4MoeCheckpointConfig,
    planes_by_layer: Vec<usize>,
    extra_planes: Option<ExtraPlanesManifest>,
    layers: Vec<SafetensorsFile>,
    preserved: SafetensorsFile,
    /// Per layer, the `hadamard-rotation` records by layer-relative tensor name.
    rotations: Vec<HashMap<String, Qwen4InputRotation>>,
    /// The manifest declares [`QWEN4_LOWRANK_EXTENSION`].
    lowrank: bool,
    ple_t2: Option<ple_t2::Codec>,
}

impl Qwen4TernaryCheckpoint {
    /// Open `dir`. The bf16 source checkpoint (for `config.json` and the PLE
    /// table) is `source` if given, else the manifest's `source`.
    ///
    /// # Errors
    /// A missing or malformed manifest, config or safetensors header, or a format
    /// this loader does not read.
    pub fn open(dir: &Path, source: Option<&Path>) -> Result<Self, NnError> {
        let manifest_path = dir.join("tritium-ternary.json");
        let manifest: Value = serde_json::from_slice(
            &std::fs::read(&manifest_path).map_err(|error| io_error(&manifest_path, error))?,
        )
        .map_err(|error| io_error(&manifest_path, error))?;
        if manifest["format"].as_str() != Some(QWEN4_TERNARY_FORMAT) {
            return Err(NnError::MissingConfig(format!(
                "{}: format {:?}, expected {QWEN4_TERNARY_FORMAT}",
                manifest_path.display(),
                manifest["format"]
            )));
        }
        let mut lowrank = false;
        let mut ple_t2 = None;
        if let Some(extensions) = manifest.get("extensions") {
            let known = extensions.as_array().is_some_and(|list| {
                list.iter().all(|extension| {
                    let name = extension.as_str();
                    lowrank |= name == Some(QWEN4_LOWRANK_EXTENSION);
                    if let Some(codec) = match name {
                        Some(QWEN4_PLE_T2_EXTENSION) => Some(ple_t2::Codec::D2),
                        Some(QWEN4_PLE_T2_B3_EXTENSION) => Some(ple_t2::Codec::B3),
                        _ => None,
                    } {
                        return ple_t2.replace(codec).is_none();
                    }
                    matches!(
                        name,
                        Some(
                            QWEN4_Q8_EXTENSION
                                | QWEN4_EXPERT_EXTRA_PLANES_EXTENSION
                                | QWEN4_LOWRANK_EXTENSION
                                | QWEN4_ROTATION_EXTENSION
                                | QWEN4_DISTILLED_DENSE_EXTENSION
                        )
                    )
                })
            });
            if !known {
                return Err(NnError::MissingConfig(format!(
                    "{}: unsupported extensions {extensions}",
                    manifest_path.display()
                )));
            }
        }
        if manifest["group_size"].as_u64() != Some(128)
            || manifest["scale_dtype"].as_str() != Some("float16")
        {
            return Err(NnError::MissingConfig(
                "the ternary checkpoint must use f16 scales over 128-column groups".into(),
            ));
        }
        // `planes` is a count, or (mixed checkpoints) a string with the counts in
        // `planes_by_layer`.
        let plane_count = |value: &Value| {
            value
                .as_u64()
                .filter(|planes| (1..=3).contains(planes))
                .map(|planes| planes as usize)
                .ok_or_else(|| NnError::MissingConfig("manifest plane counts must be 1..=3".into()))
        };
        let uniform = manifest["planes"]
            .as_u64()
            .map(|_| plane_count(&manifest["planes"]));
        let source = match source {
            Some(source) => source.to_owned(),
            None => PathBuf::from(manifest["source"].as_str().ok_or_else(|| {
                NnError::MissingConfig("manifest names no source checkpoint".into())
            })?),
        };
        let config_path = source.join("config.json");
        let config = Qwen4MoeCheckpointConfig::from_hf_config(
            &std::fs::read_to_string(&config_path)
                .map_err(|error| io_error(&config_path, error))?,
        )?;
        let layer_count = config.text.layer_types.len();
        let t2_file = dir.join(ple_t2::FILE);
        if ple_t2.is_some() != t2_file.try_exists().map_err(|e| io_error(&t2_file, e))? {
            return Err(NnError::MissingConfig(
                "one T2 codec declaration and ple-t2.safetensors must occur together".into(),
            ));
        }
        if ple_t2.is_some()
            && !config
                .text
                .ple
                .as_ref()
                .is_some_and(|p| p.layer_ids == [2] && p.head_dim() == 128)
        {
            return Err(NnError::MissingConfig(
                "T2 requires a single G128 PLE at layer 1".into(),
            ));
        }
        let planes_by_layer = match (uniform, manifest["planes_by_layer"].as_array()) {
            (_, Some(by_layer)) => by_layer
                .iter()
                .map(plane_count)
                .collect::<Result<Vec<_>, _>>()?,
            (Some(uniform), None) => vec![uniform?; layer_count],
            (None, None) => {
                return Err(NnError::MissingConfig(
                    "manifest gives neither planes nor planes_by_layer".into(),
                ));
            }
        };
        if planes_by_layer.len() != layer_count {
            return Err(NnError::MissingConfig(format!(
                "manifest planes_by_layer has {} entries for {layer_count} layers",
                planes_by_layer.len()
            )));
        }
        let rotations = manifest_rotations(&manifest, layer_count)?;
        let declared = manifest["extensions"].as_array().is_some_and(|list| {
            list.iter()
                .any(|extension| extension.as_str() == Some(QWEN4_EXPERT_EXTRA_PLANES_EXTENSION))
        });
        let extra_planes = ExtraPlanesManifest::parse(
            &manifest,
            declared,
            &planes_by_layer,
            config.text.moe.num_experts as usize,
        )?;
        let layers = (0..layer_count)
            .map(|index| SafetensorsFile::open(&dir.join(format!("layer-{index:02}.safetensors"))))
            .collect::<Result<Vec<_>, _>>()?;
        let preserved = SafetensorsFile::open(&dir.join("preserved.safetensors"))?;
        Ok(Self {
            dir: dir.to_owned(),
            source,
            config,
            planes_by_layer,
            extra_planes,
            layers,
            preserved,
            rotations,
            lowrank,
            ple_t2,
        })
    }

    /// The checkpoint directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The bf16 source checkpoint directory.
    #[must_use]
    pub fn source(&self) -> &Path {
        &self.source
    }

    /// The model config.
    #[must_use]
    pub const fn config(&self) -> &Qwen4MoeCheckpointConfig {
        &self.config
    }

    /// The text config.
    #[must_use]
    pub const fn text(&self) -> &Qwen4MoeTextConfig {
        &self.config.text
    }

    /// Whether every indexed attention layer has the flagship QSA weights.
    /// Checks only tensor headers.
    #[must_use]
    pub fn has_qsa_weights(&self) -> bool {
        let cfg = self.text();
        cfg.indexer.budget == 2048
            && cfg.indexer.compress_ratio == 4
            && cfg.indexer.kv_heads == 1
            && cfg.indexer.n_heads == 4
            && cfg.indexer.head_dim == 128
            && cfg.full_attention.num_key_value_heads == 2
            && cfg.full_attention.head_dim == 256
            && cfg
                .layer_types
                .iter()
                .filter(|t| matches!(t, crate::Qwen4MoeLayerType::IndexedAttention))
                .count()
                == 10
            && cfg.layer_types.iter().enumerate().all(|(i, t)| {
                if !matches!(t, crate::Qwen4MoeLayerType::IndexedAttention) {
                    return true;
                }
                let Ok(file) = self.layer(i) else {
                    return false;
                };
                let check = |stem: &str, shape: &[usize]| {
                    file.entry(&format!(
                        "model.language_model.layers.{i}.self_attn.indexer.{stem}.weight"
                    ))
                    .is_ok_and(|e| e.dtype == "BF16" && e.shape == shape)
                };
                check("index_qk_proj", &[640, 2048])
                    && check("q_layernorm", &[128])
                    && check("k_layernorm", &[128])
            })
    }

    fn layer(&self, index: usize) -> Result<&SafetensorsFile, NnError> {
        self.layers
            .get(index)
            .ok_or_else(|| missing(&format!("layer {index}")))
    }

    /// Ternary tensor `stem` (`<stem>.trits_d2`, `<stem>.scales`) of layer
    /// `layer` as a `[rows, cols]` matrix; leading dims after the planes fold into
    /// the rows.
    ///
    /// # Errors
    /// A missing tensor or one of the wrong geometry.
    pub fn ternary(
        &self,
        layer: usize,
        stem: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Qwen4TernaryTensor, NnError> {
        let file = self.layer(layer)?;
        let name = format!("model.language_model.layers.{layer}.{stem}");
        let trits = file.entry(&format!("{name}.trits_d2"))?;
        let planes = *trits.shape.first().ok_or_else(|| missing(&name))?;
        if planes != self.layer_planes(layer) {
            return Err(NnError::MissingTensor(format!(
                "{name} has {planes} planes; the manifest declares {} for layer {layer}",
                self.layer_planes(layer)
            )));
        }
        let shape = MultiplaneD2Shape::new(planes, rows, cols)
            .map_err(|error| NnError::Backend(format!("{name}: {error}")))?;
        let folded = |dims: &[usize], last: usize| {
            dims.len() >= 3
                && dims[0] == planes
                && dims[1..dims.len() - 1].iter().product::<usize>() == rows
                && dims[dims.len() - 1] == last
        };
        let scales = file.entry(&format!("{name}.scales"))?;
        if trits.dtype != "U8"
            || scales.dtype != "F16"
            || !folded(&trits.shape, cols / 4)
            || !folded(&scales.shape, cols / 128)
        {
            return Err(NnError::MissingTensor(format!(
                "{name} is {} {:?} / {} {:?}, expected {planes} planes of {rows}x{cols}",
                trits.dtype, trits.shape, scales.dtype, scales.shape
            )));
        }
        let trits_d2 = file.read_range(trits, 0, shape.d2_len())?;
        let scale_bytes = file.read_range(scales, 0, shape.scales_len() * 2)?;
        Ok(Qwen4TernaryTensor {
            shape,
            trits_d2,
            scales: scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect(),
        })
    }

    /// The input rotation of tensor `stem` of layer `layer` (the
    /// `hadamard-rotation` extension), or `None` when it is stored unrotated.
    #[must_use]
    pub fn rotation(&self, layer: usize, stem: &str) -> Option<Qwen4InputRotation> {
        self.rotations
            .get(layer)
            .and_then(|records| records.get(stem))
            .copied()
    }

    /// Whether any tensor of the checkpoint is stored rotated.
    #[must_use]
    pub fn has_rotations(&self) -> bool {
        self.rotations.iter().any(|records| !records.is_empty())
    }

    /// Dense f32 `[rows, cols]` weights of linear `stem` of layer `layer` in the
    /// input basis: [`Self::dequantize_linear`] (any expert extra planes folded
    /// in), with any rotation undone (`W = (W R^T) R`, each stored row `w'`
    /// mapped to `R^T w'`). This is `W_hat`: a low-rank correction
    /// ([`Self::lowrank`], [`Self::lowrank_experts`]) acts on the unrotated
    /// input and is added to it, not to the stored planes.
    ///
    /// # Errors
    /// As [`Self::dequantize_linear`], or a rotation wider than `cols`.
    pub fn input_basis_weights(
        &self,
        layer: usize,
        stem: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, NnError> {
        let mut weights = self.dequantize_linear(layer, stem, rows, cols)?;
        if let Some(rotation) = self.rotation(layer, stem) {
            if self.is_q8(layer, stem) {
                return Err(NnError::MissingTensor(format!(
                    "layer {layer} {stem}: a Q8_0 linear carries a rotation"
                )));
            }
            if rotation.width() != cols {
                return Err(NnError::MissingTensor(format!(
                    "layer {layer} {stem}: a {}-wide rotation on {cols} columns",
                    rotation.width()
                )));
            }
            rotation.unrotate_rows(&mut weights)?;
        }
        Ok(weights)
    }

    /// Whether layer `layer` stores `stem` as Q8_0 (`<stem>.q8_0`).
    #[must_use]
    pub fn is_q8(&self, layer: usize, stem: &str) -> bool {
        self.layer(layer).is_ok_and(|file| {
            file.entries
                .contains_key(&format!("model.language_model.layers.{layer}.{stem}.q8_0"))
        })
    }

    /// Q8_0 tensor `stem` (`<stem>.q8_0`, `<stem>.q8_0_scales`) of layer `layer`.
    ///
    /// # Errors
    /// A missing tensor or one of the wrong geometry.
    pub fn q8(
        &self,
        layer: usize,
        stem: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Qwen4Q8Tensor, NnError> {
        if cols == 0 || !cols.is_multiple_of(Q8_BLOCK) {
            return Err(NnError::MissingTensor(format!(
                "{stem}: {cols} columns are not whole Q8_0 blocks"
            )));
        }
        let file = self.layer(layer)?;
        let name = format!("model.language_model.layers.{layer}.{stem}");
        let codes = file.bytes(&format!("{name}.q8_0"), "I8", &[rows, cols])?;
        let scales = file.u16s(
            &format!("{name}.q8_0_scales"),
            "F16",
            &[rows, cols / Q8_BLOCK],
        )?;
        Ok(Qwen4Q8Tensor {
            rows,
            cols,
            codes: codes.into_iter().map(u8::cast_signed).collect(),
            scales,
        })
    }

    /// Linear `stem` of layer `layer`, ternary or Q8_0, whichever the layer holds.
    ///
    /// # Errors
    /// As [`Self::ternary`] / [`Self::q8`].
    pub fn linear(
        &self,
        layer: usize,
        stem: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Qwen4Linear, NnError> {
        if self.is_q8(layer, stem) {
            self.q8(layer, stem, rows, cols).map(Qwen4Linear::Q8)
        } else {
            self.ternary(layer, stem, rows, cols)
                .map(Qwen4Linear::Ternary)
        }
    }

    /// bf16 bits of layer tensor `suffix` (`model.language_model.layers.N.<suffix>`).
    ///
    /// # Errors
    /// A missing tensor or one of the wrong shape.
    pub fn layer_bf16(
        &self,
        layer: usize,
        suffix: &str,
        shape: &[usize],
    ) -> Result<Vec<u16>, NnError> {
        self.layer(layer)?.bf16_bits(
            &format!("model.language_model.layers.{layer}.{suffix}"),
            shape,
        )
    }

    /// Layer tensor `suffix`, bf16 widened to f32.
    ///
    /// # Errors
    /// A missing tensor or one of the wrong shape.
    pub fn layer_f32(
        &self,
        layer: usize,
        suffix: &str,
        shape: &[usize],
    ) -> Result<Vec<f32>, NnError> {
        self.layer(layer)?.bf16_f32(
            &format!("model.language_model.layers.{layer}.{suffix}"),
            shape,
        )
    }

    /// Layer tensor `suffix` as i64.
    ///
    /// # Errors
    /// A missing tensor or one of the wrong shape.
    pub fn layer_i64(
        &self,
        layer: usize,
        suffix: &str,
        shape: &[usize],
    ) -> Result<Vec<i64>, NnError> {
        self.layer(layer)?.i64s(
            &format!("model.language_model.layers.{layer}.{suffix}"),
            shape,
        )
    }

    /// bf16 bits of a `preserved.safetensors` tensor.
    ///
    /// # Errors
    /// A missing tensor or one of the wrong shape.
    pub fn preserved_bf16(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>, NnError> {
        self.preserved.bf16_bits(name, shape)
    }

    /// A `preserved.safetensors` tensor widened to f32.
    ///
    /// # Errors
    /// A missing tensor or one of the wrong shape.
    pub fn preserved_f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, NnError> {
        self.preserved.bf16_f32(name, shape)
    }

    /// Planes the manifest declares for decoder layer `layer` (0 past the end).
    #[must_use]
    pub fn layer_planes(&self, layer: usize) -> usize {
        self.planes_by_layer.get(layer).copied().unwrap_or(0)
    }

    /// Routed experts of layer `layer` that the manifest gives extra planes
    /// (ascending; empty without the `expert-extra-planes` extension).
    #[must_use]
    pub fn extra_plane_experts(&self, layer: usize) -> &[u32] {
        self.extra_planes
            .as_ref()
            .and_then(|extra| extra.experts_by_layer.get(layer))
            .map_or(&[], Vec::as_slice)
    }

    /// The extra planes of layer `layer`'s routed experts, or `None` when the
    /// layer has none.
    ///
    /// # Errors
    /// A slot map that disagrees with the manifest, extra-plane tensors of the
    /// wrong geometry or missing for experts the manifest lists, or a slot map or
    /// extra-plane tensors in a layer the manifest gives no extra-plane experts
    /// (including a checkpoint that does not declare the extension).
    pub fn expert_extra_planes(
        &self,
        layer: usize,
    ) -> Result<Option<Qwen4ExpertExtraPlanes>, NnError> {
        let file = self.layer(layer)?;
        let prefix = format!("model.language_model.layers.{layer}.");
        let slots_name = format!("{prefix}{EXTRA_PLANE_SLOTS_TENSOR}");
        let listed = self.extra_plane_experts(layer);
        if listed.is_empty() {
            // The stack planes of an expert with extra planes come from a joint
            // fit: reading them alone would run a degraded expert.
            let stray = std::iter::once(slots_name)
                .chain(EXPERT_STEMS.iter().flat_map(|stem| {
                    ["trits_d2", "scales"]
                        .map(|part| format!("{prefix}{stem}{EXTRA_PLANE_SUFFIX}.{part}"))
                }))
                .find(|name| file.entries.contains_key(name));
            if let Some(name) = stray {
                return Err(NnError::MissingConfig(format!(
                    "layer {layer} stores {name} but the manifest gives it no extra-plane experts"
                )));
            }
            return Ok(None);
        }
        let Some(extra) = self.extra_planes.as_ref() else {
            return Ok(None);
        };
        let text = &self.config.text;
        let experts = text.moe.num_experts as usize;
        let inter = text.moe.moe_intermediate_size as usize;
        let hidden = text.hidden_size as usize;
        let slots: Vec<i32> = file
            .bytes(&slots_name, "I32", &[experts])?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| i32::from_le_bytes(*word))
            .collect();
        let slots = ExpertSlotMap::from_slots(&slots)
            .map_err(|error| NnError::MissingTensor(format!("{slots_name}: {error}")))?;
        let mut stored = slots.experts().to_vec();
        stored.sort_unstable();
        if stored != listed {
            return Err(NnError::MissingConfig(format!(
                "{slots_name} gives extra planes to experts {stored:?}; the manifest lists \
                 {listed:?}"
            )));
        }
        let n = slots.len();
        let gate_up = self.extra_plane_tensor(
            layer,
            &format!("mlp.experts.gate_up_proj{EXTRA_PLANE_SUFFIX}"),
            extra.planes,
            n * 2 * inter,
            hidden,
        )?;
        let down = self.extra_plane_tensor(
            layer,
            &format!("mlp.experts.down_proj{EXTRA_PLANE_SUFFIX}"),
            extra.planes,
            n * hidden,
            inter,
        )?;
        Ok(Some(Qwen4ExpertExtraPlanes {
            slots,
            gate_up,
            down,
        }))
    }

    /// Dense f32 weights `[rows, cols]` of linear `stem` of layer `layer`, whatever
    /// it is stored as: ternary planes, Q8_0, or a routed-expert stack with extra
    /// planes (each such expert at its stack planes plus its slot's).
    ///
    /// # Errors
    /// As [`Self::linear`] and [`Self::expert_extra_planes`].
    pub fn dequantize_linear(
        &self,
        layer: usize,
        stem: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, NnError> {
        if EXPERT_STEMS.contains(&stem)
            && let Some(extra) = self.expert_extra_planes(layer)?
            && let Some(planes) = extra.projection(stem)
        {
            let base = self.ternary(layer, stem, rows, cols)?;
            return extra.dequantize_stack(&base, planes);
        }
        self.linear(layer, stem, rows, cols)?.dequantize()
    }

    /// An extra-plane tensor `<stem>.trits_d2` / `<stem>.scales` of `planes`
    /// planes, as a `[rows, cols]` matrix (leading dims after the planes fold
    /// into the rows). [`Self::ternary`]'s reader with an explicit plane count:
    /// extra planes do not have the layer's.
    fn extra_plane_tensor(
        &self,
        layer: usize,
        stem: &str,
        planes: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Qwen4TernaryTensor, NnError> {
        let file = self.layer(layer)?;
        let name = format!("model.language_model.layers.{layer}.{stem}");
        let shape = MultiplaneD2Shape::new(planes, rows, cols)
            .map_err(|error| NnError::Backend(format!("{name}: {error}")))?;
        let folded = |dims: &[usize], last: usize| {
            dims.len() >= 3
                && dims[0] == planes
                && dims[1..dims.len() - 1].iter().product::<usize>() == rows
                && dims[dims.len() - 1] == last
        };
        let trits = file.entry(&format!("{name}.trits_d2"))?;
        let scales = file.entry(&format!("{name}.scales"))?;
        if trits.dtype != "U8"
            || scales.dtype != "F16"
            || !folded(&trits.shape, cols / 4)
            || !folded(&scales.shape, cols / 128)
        {
            return Err(NnError::MissingTensor(format!(
                "{name} is {} {:?} / {} {:?}, expected {planes} planes of {rows}x{cols}",
                trits.dtype, trits.shape, scales.dtype, scales.shape
            )));
        }
        let trits_d2 = file.read_range(trits, 0, shape.d2_len())?;
        let scale_bytes = file.read_range(scales, 0, shape.scales_len() * 2)?;
        Ok(Qwen4TernaryTensor {
            shape,
            trits_d2,
            scales: scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect(),
        })
    }

    /// The PLE n-gram table of PLE module `ple_index` (decoder layer `layer`),
    /// from the declared packed rows or, by default, the bf16 source shards.
    ///
    /// # Errors
    /// Missing shards or a table that disagrees with the hasher's row count.
    pub fn ple_table(&self, layer: usize, ple_index: usize) -> Result<Qwen4PleShardTable, NnError> {
        let ple = self
            .config
            .text
            .ple
            .as_ref()
            .ok_or_else(|| NnError::MissingConfig("config has no PLE".into()))?;
        let hasher = Qwen4PleNgramHasher::new(ple, self.config.text.vocab_size, ple_index)?;
        if let Some(codec) = self.ple_t2 {
            if layer != 1 || ple_index != 0 {
                return Err(NnError::MissingConfig("incorrect PLE index for T2".into()));
            }
            return Qwen4PleShardTable::open_t2(&self.dir, hasher.padded_rows(), codec);
        }
        Qwen4PleShardTable::open(
            &self.source,
            &format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding"),
            hasher.padded_rows(),
            ple.head_dim() as usize,
        )
    }
}

/// File-backed PLE rows, from the source BF16 shards or a packed T2 checkpoint.
#[derive(Debug)]
pub struct Qwen4PleShardTable {
    storage: PleStorage,
    rows: u64,
    row_dim: usize,
}

#[derive(Debug)]
enum PleStorage {
    Bf16 {
        shards: Vec<(Arc<SafetensorsFile>, Entry)>,
        rows_per_shard: u64,
    },
    T2(ple_t2::PackedRows),
}

impl Qwen4PleShardTable {
    /// Index the shards of `prefix` across the safetensors files of `dir`.
    ///
    /// # Errors
    /// Missing or unequal shards, or a total row count other than `rows`.
    pub fn open(dir: &Path, prefix: &str, rows: u64, row_dim: usize) -> Result<Self, NnError> {
        let mut found: HashMap<usize, (Arc<SafetensorsFile>, Entry)> = HashMap::new();
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|error| io_error(dir, error))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        paths.sort();
        let shard_prefix = format!("{prefix}.shard_");
        for path in paths {
            let file = Arc::new(SafetensorsFile::open(&path)?);
            let names: Vec<(usize, Entry)> = file
                .entries
                .iter()
                .filter_map(|(name, entry)| {
                    let index = name.strip_prefix(&shard_prefix)?.strip_suffix(".weight")?;
                    Some((index.parse().ok()?, entry.clone()))
                })
                .collect();
            for (index, entry) in names {
                found.insert(index, (Arc::clone(&file), entry));
            }
        }
        let count = found.len();
        let mut shards = Vec::with_capacity(count);
        for index in 0..count {
            shards.push(
                found
                    .remove(&index)
                    .ok_or_else(|| missing(&format!("{shard_prefix}{index}.weight")))?,
            );
        }
        let rows_per_shard = shards
            .first()
            .map(|(_, entry)| entry.shape.first().copied().unwrap_or(0) as u64)
            .ok_or_else(|| missing(&format!("{shard_prefix}0.weight")))?;
        for (_, entry) in &shards {
            if entry.dtype != "BF16" || entry.shape != [rows_per_shard as usize, row_dim] {
                return Err(NnError::MissingTensor(format!(
                    "{prefix} shards must all be BF16 [{rows_per_shard}, {row_dim}]"
                )));
            }
        }
        if rows_per_shard * count as u64 != rows {
            return Err(NnError::Shape {
                expected: rows as usize,
                got: (rows_per_shard * count as u64) as usize,
            });
        }
        Ok(Self {
            storage: PleStorage::Bf16 {
                shards,
                rows_per_shard,
            },
            rows,
            row_dim,
        })
    }
}

impl Qwen4PleEmbeddingTable for Qwen4PleShardTable {
    #[cfg(feature = "qwen4-feedback")]
    fn copy_b3(&self, dst: &mut [u8]) -> Result<(), NnError> {
        match &self.storage {
            PleStorage::T2(packed) if self.rows * 56 == dst.len() as u64 => packed.copy_b3(dst),
            _ => Err(NnError::Backend("invalid feedback table".into())),
        }
    }

    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_dim(&self) -> usize {
        self.row_dim
    }

    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), NnError> {
        use rayon::prelude::*;
        let dim = self.row_dim;
        if out.len() != rows.len().saturating_mul(dim) {
            return Err(NnError::Shape {
                expected: rows.len().saturating_mul(dim),
                got: out.len(),
            });
        }
        let (shards, rows_per_shard) = match &self.storage {
            PleStorage::Bf16 {
                shards,
                rows_per_shard,
            } => (shards, *rows_per_shard),
            PleStorage::T2(table) => return table.gather(rows, out, self.rows),
        };
        // Rows sit far apart on disk; read them concurrently.
        out.par_chunks_mut(dim)
            .zip(rows.par_iter())
            .try_for_each(|(slot, &row)| {
                if row >= self.rows {
                    return Err(NnError::Shape {
                        expected: self.rows as usize,
                        got: row as usize,
                    });
                }
                let (file, entry) = &shards[(row / rows_per_shard) as usize];
                let local = row % rows_per_shard;
                let bytes = file.read_range(entry, local * dim as u64 * 2, dim * 2)?;
                for (value, pair) in slot.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *value = bf16::from_bits(u16::from_le_bytes(*pair)).to_f32();
                }
                Ok(())
            })
    }
}

/// The manifest `format` of an int8 PLE table directory
/// (`scripts/qwen4-ple-int8.py`).
pub const QWEN4_PLE_INT8_FORMAT: &str = "tritium.qwen4-ple-int8-rows-v1";

/// Where a [`Qwen4PleInt8Table`] keeps its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4PleInt8Residency {
    /// Read the whole table into one host allocation (about 20.8 GB for
    /// Qwen4-35B-A3B). Ordinary pageable memory, like the IQ4_NL table: the
    /// device never reads the table (each token's 16 rows reach it through the
    /// per-step input copy), so pinning would buy nothing.
    InMemory,
    /// Positioned reads per row from the file (130 bytes each), served by the
    /// page cache: the fallback when the host cannot spare the RAM.
    File,
}

enum Int8Rows {
    Memory(Vec<u8>),
    File(SafetensorsFile, Entry),
}

/// The PLE n-gram table as per-row int8: each row is an f16 scale `d` followed
/// by `row_dim` int8 codes, `x = q * d` (format [`QWEN4_PLE_INT8_FORMAT`],
/// written by `scripts/qwen4-ple-int8.py` from the bf16 shards: half the bytes
/// of bf16, relative L2 error ~0.0065 per row).
pub struct Qwen4PleInt8Table {
    rows: u64,
    row_dim: usize,
    storage: Int8Rows,
}

impl std::fmt::Debug for Qwen4PleInt8Table {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Qwen4PleInt8Table")
            .field("rows", &self.rows)
            .field("row_dim", &self.row_dim)
            .field("residency", &self.residency())
            .finish()
    }
}

impl Qwen4PleInt8Table {
    /// The tensor holding the `[rows, 2 + row_dim]` records.
    pub const TENSOR: &'static str = "ple_int8_rows";

    /// Open the table directory `dir` (`ple-int8.json`, `ple-int8.safetensors`).
    ///
    /// # Errors
    /// A missing or malformed manifest or file, or a record width that is not
    /// `2 + row_dim`.
    pub fn open(dir: &Path, residency: Qwen4PleInt8Residency) -> Result<Self, NnError> {
        let manifest_path = dir.join("ple-int8.json");
        let manifest: Value = serde_json::from_slice(
            &std::fs::read(&manifest_path).map_err(|error| io_error(&manifest_path, error))?,
        )
        .map_err(|error| io_error(&manifest_path, error))?;
        if manifest["format"].as_str() != Some(QWEN4_PLE_INT8_FORMAT) {
            return Err(NnError::MissingConfig(format!(
                "{}: format {:?}, expected {QWEN4_PLE_INT8_FORMAT}",
                manifest_path.display(),
                manifest["format"]
            )));
        }
        let file_name = manifest["file"].as_str().unwrap_or("ple-int8.safetensors");
        Self::open_file(&dir.join(file_name), residency)
    }

    /// Open a records file directly.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_file(path: &Path, residency: Qwen4PleInt8Residency) -> Result<Self, NnError> {
        let file = SafetensorsFile::open(path)?;
        let entry = file.entry(Self::TENSOR)?.clone();
        let (rows, width) = match entry.shape[..] {
            [rows, width] if entry.dtype == "U8" && width > 2 => (rows as u64, width),
            _ => {
                return Err(NnError::MissingTensor(format!(
                    "{}: {} is {} {:?}, expected U8 [rows, 2 + row_dim]",
                    path.display(),
                    Self::TENSOR,
                    entry.dtype,
                    entry.shape
                )));
            }
        };
        if entry.len != rows * width as u64 {
            return Err(io_error(
                path,
                "record tensor length disagrees with its shape",
            ));
        }
        let storage = match residency {
            Qwen4PleInt8Residency::File => Int8Rows::File(file, entry),
            Qwen4PleInt8Residency::InMemory => {
                let total = usize::try_from(entry.len)
                    .map_err(|_| io_error(path, "table too large for memory"))?;
                let mut bytes = vec![0u8; total];
                const CHUNK: usize = 256 << 20;
                for (index, chunk) in bytes.chunks_mut(CHUNK).enumerate() {
                    read_exact_at(&file.file, chunk, entry.start + (index * CHUNK) as u64)
                        .map_err(|error| io_error(path, error))?;
                }
                Int8Rows::Memory(bytes)
            }
        };
        Ok(Self {
            rows,
            row_dim: width - 2,
            storage,
        })
    }

    /// Where the rows live.
    #[must_use]
    pub const fn residency(&self) -> Qwen4PleInt8Residency {
        match self.storage {
            Int8Rows::Memory(_) => Qwen4PleInt8Residency::InMemory,
            Int8Rows::File(..) => Qwen4PleInt8Residency::File,
        }
    }

    /// Decode one `[f16 scale, row_dim x i8]` record into `out` (`row_dim` f32).
    ///
    /// # Errors
    /// `record` is not `out.len() + 2` bytes.
    pub fn decode_record(record: &[u8], out: &mut [f32]) -> Result<(), NnError> {
        if record.len() != out.len() + 2 {
            return Err(NnError::Shape {
                expected: out.len() + 2,
                got: record.len(),
            });
        }
        let scale = half::f16::from_le_bytes([record[0], record[1]]).to_f32();
        for (value, &code) in out.iter_mut().zip(&record[2..]) {
            *value = f32::from(code.cast_signed()) * scale;
        }
        Ok(())
    }
}

impl Qwen4PleEmbeddingTable for Qwen4PleInt8Table {
    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_dim(&self) -> usize {
        self.row_dim
    }

    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), NnError> {
        let dim = self.row_dim;
        let width = dim + 2;
        if out.len() != rows.len() * dim {
            return Err(NnError::Shape {
                expected: rows.len() * dim,
                got: out.len(),
            });
        }
        for (&row, slot) in rows.iter().zip(out.chunks_exact_mut(dim)) {
            if row >= self.rows {
                return Err(NnError::Shape {
                    expected: usize::try_from(self.rows).unwrap_or(usize::MAX),
                    got: usize::try_from(row).unwrap_or(usize::MAX),
                });
            }
            match &self.storage {
                Int8Rows::Memory(bytes) => {
                    let start = row as usize * width;
                    Self::decode_record(&bytes[start..start + width], slot)?;
                }
                Int8Rows::File(file, entry) => {
                    let record = file.read_range(entry, row * width as u64, width)?;
                    Self::decode_record(&record, slot)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod ple_int8_tests {
    use super::*;

    /// The converter's quantizer (`ple_int8_quantize_rows`), for test data.
    fn quantize(row: &[f32]) -> Vec<u8> {
        let amax = row.iter().fold(0.0f32, |acc, value| acc.max(value.abs()));
        let scale = half::f16::from_f32(amax / 127.0);
        let d = scale.to_f32();
        let mut out = scale.to_le_bytes().to_vec();
        out.extend(row.iter().map(|&value| {
            let code = if d > 0.0 {
                (value / d).round_ties_even().clamp(-127.0, 127.0)
            } else {
                0.0
            };
            (code as i8).cast_unsigned()
        }));
        out
    }

    fn write_table(dir: &Path, rows: &[Vec<f32>]) {
        let dim = rows[0].len();
        let data: Vec<u8> = rows.iter().flat_map(|row| quantize(row)).collect();
        let mut header = serde_json::json!({
            "ple_int8_rows": {
                "dtype": "U8",
                "shape": [rows.len(), dim + 2],
                "data_offsets": [0, data.len()],
            }
        })
        .to_string()
        .into_bytes();
        header.resize(header.len().div_ceil(8) * 8, b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        std::fs::write(dir.join("ple-int8.safetensors"), file).unwrap();
        std::fs::write(
            dir.join("ple-int8.json"),
            serde_json::json!({"format": QWEN4_PLE_INT8_FORMAT, "file": "ple-int8.safetensors"})
                .to_string(),
        )
        .unwrap();
    }

    fn sample_rows(count: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut state = 0x9e37_79b9_u32;
        (0..count)
            .map(|row| {
                (0..dim)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let unit = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                        // bf16-representable values of varying row magnitude; row 3 is zero.
                        if row == 3 {
                            0.0
                        } else {
                            bf16::from_f32(unit * (1.0 + row as f32)).to_f32()
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn int8_rows_gather_in_both_residencies_within_the_quantization_bound() {
        let dir = std::env::temp_dir().join(format!("qwen4-ple-int8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (count, dim) = (9, 128);
        let rows = sample_rows(count, dim);
        write_table(&dir, &rows);
        let wanted = [7u64, 0, 3, 7, 8];
        let mut results = Vec::new();
        for residency in [Qwen4PleInt8Residency::InMemory, Qwen4PleInt8Residency::File] {
            let table = Qwen4PleInt8Table::open(&dir, residency).unwrap();
            assert_eq!(table.residency(), residency);
            assert_eq!((table.rows(), table.row_dim()), (count as u64, dim));
            let mut out = vec![f32::NAN; wanted.len() * dim];
            table.gather_rows(&wanted, &mut out).unwrap();
            for (&row, got) in wanted.iter().zip(out.chunks_exact(dim)) {
                let exact = &rows[row as usize];
                let amax = exact.iter().fold(0.0f32, |acc, value| acc.max(value.abs()));
                // Half a code step, plus the f16 rounding of the scale over 127 codes.
                let bound = amax / 127.0 * 127.0f32.mul_add(2f32.powi(-11), 0.5) + 1e-7;
                for (a, b) in exact.iter().zip(got) {
                    assert!(
                        (a - b).abs() <= bound,
                        "row {row}: {a} vs {b} (bound {bound})"
                    );
                }
                if row == 3 {
                    assert!(got.iter().all(|&value| value == 0.0));
                }
            }
            // Errors: a wrong buffer length and an out-of-range row.
            assert!(table.gather_rows(&wanted, &mut out[1..]).is_err());
            let mut one = vec![0.0; dim];
            assert!(table.gather_rows(&[count as u64], &mut one).is_err());
            results.push(out);
        }
        assert_eq!(
            results[0], results[1],
            "residencies must decode identically"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn int8_table_rejects_a_foreign_manifest() {
        let dir = std::env::temp_dir().join(format!("qwen4-ple-int8-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_table(&dir, &sample_rows(2, 8));
        std::fs::write(dir.join("ple-int8.json"), r#"{"format": "something-else"}"#).unwrap();
        assert!(Qwen4PleInt8Table::open(&dir, Qwen4PleInt8Residency::File).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(feature = "cuda")]
pub use resident::{Qwen4ResidentLoadOptions, Qwen4TernaryResident};

#[cfg(feature = "cuda")]
mod resident {
    use super::*;
    use crate::qwen4_moe_config::Qwen4MoeLayerType;
    use rayon::prelude::*;
    use tritium_cuda::{
        CudaBackend, Qwen4Resident, Qwen4ResidentHyperSpec, Qwen4ResidentLayerRotation,
        Qwen4ResidentLayerSpec, Qwen4ResidentLinear, Qwen4ResidentMixerSpec, Qwen4ResidentPleSpec,
        Qwen4ResidentRotation, Qwen4ResidentSharedExpert, Qwen4ResidentSpec, SaltV2ResidentTensor,
    };
    use tritium_cuda::{Qwen4ResidentIndexerSpec, Qwen4ResidentOptions, Qwen4ResidentQsaSpec};
    use tritium_format::expert_extra_planes::{
        expert_b3_lens, pack_expert_b3_into, ragged_row_planes,
    };
    use tritium_format::multiplane_d2::pack_d2_planes_b3_into;

    /// Whether decoder layer `index` is a DeltaNet layer.
    fn is_deltanet(text: &Qwen4MoeTextConfig, index: usize) -> bool {
        matches!(
            text.layer_types.get(index),
            Some(Qwen4MoeLayerType::DeltaNet)
        )
    }

    /// The online input rotations of layer `index` (the `hadamard-rotation`
    /// extension): each input site's ternary projections must share one rotation
    /// (they read one rotated activation); its Q8_0 projections must have none.
    fn site_rotations(
        checkpoint: &Qwen4TernaryCheckpoint,
        index: usize,
        deltanet: bool,
    ) -> Result<Qwen4ResidentLayerRotation, NnError> {
        let site = |stems: &[&str]| -> Result<Option<Qwen4ResidentRotation>, NnError> {
            let mut shared: Option<Option<Qwen4InputRotation>> = None;
            for &stem in stems {
                let rotation = checkpoint.rotation(index, stem);
                if checkpoint.is_q8(index, stem) {
                    if rotation.is_some() {
                        return Err(NnError::MissingConfig(format!(
                            "layer {index} {stem}: a Q8_0 linear carries a rotation"
                        )));
                    }
                    continue;
                }
                match shared {
                    None => shared = Some(rotation),
                    Some(previous) if previous == rotation => {}
                    Some(_) => {
                        return Err(NnError::MissingConfig(format!(
                            "layer {index}: {stems:?} read one input but differ in rotation"
                        )));
                    }
                }
            }
            shared
                .flatten()
                .map(|rotation| {
                    Qwen4ResidentRotation::new(rotation.block(), rotation.signs())
                        .map_err(backend_error)
                })
                .transpose()
        };
        let (mixer_in, mixer_out): (&[&str], &[&str]) = if deltanet {
            (
                &[
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                ],
                &["linear_attn.out_proj.weight"],
            )
        } else {
            (
                &[
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                &["self_attn.o_proj.weight"],
            )
        };
        Ok(Qwen4ResidentLayerRotation {
            mixer_in: site(mixer_in)?,
            mixer_out: site(mixer_out)?,
            experts_in: site(&[
                "mlp.experts.gate_up_proj",
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
            ])?,
            experts_down: site(&[
                "mlp.experts.down_proj",
                "mlp.shared_expert.down_proj.weight",
            ])?,
        })
    }

    /// How to build a [`Qwen4TernaryResident`].
    #[derive(Debug, Clone)]
    pub struct Qwen4ResidentLoadOptions {
        /// Context to allocate: capped at the indexer budget by
        /// [`Qwen4TernaryResident::load`] (dense attention), at
        /// `max_position_embeddings` by [`Qwen4TernaryResident::load_qsa`].
        pub max_context: usize,
        /// Record the state after every layer (parity aid).
        pub capture_layers: bool,
        /// Load only the first `layers` decoder layers (debugging; the head still
        /// runs). `None` loads all.
        pub layers: Option<usize>,
    }

    impl Default for Qwen4ResidentLoadOptions {
        fn default() -> Self {
            Self {
                max_context: 2048,
                capture_layers: false,
                layers: None,
            }
        }
    }

    /// Whether prompts prefill in row-batched chunks (default on;
    /// `TRITIUM_QWEN4_BATCHED_PREFILL=0` feeds them one decode step at a time,
    /// the reference the batched path is gated bit-identical against).
    fn batched_prefill_enabled() -> bool {
        std::env::var("TRITIUM_QWEN4_BATCHED_PREFILL").as_deref() != Ok("0")
    }

    fn backend_error(error: impl std::fmt::Display) -> NnError {
        NnError::Backend(error.to_string())
    }

    /// Pack `parts` (one width, one plane count) into one stacked resident tensor,
    /// rows in part order.
    fn upload_stacked(
        cuda: &CudaBackend,
        parts: &[&Qwen4TernaryTensor],
    ) -> Result<Arc<SaltV2ResidentTensor>, NnError> {
        let first = parts
            .first()
            .ok_or_else(|| backend_error("empty stack"))?
            .shape;
        if parts
            .iter()
            .any(|part| part.shape.cols != first.cols || part.shape.planes != first.planes)
        {
            return Err(backend_error(
                "stacked ternary tensors disagree on width or planes",
            ));
        }
        let rows: usize = parts.iter().map(|part| part.shape.rows).sum();
        let mut payload = vec![0u8; first.b3_payload_len(rows)];
        let mut scales = vec![0u16; first.b3_scales_len(rows)];
        let mut payload_rest = payload.as_mut_slice();
        let mut scale_rest = scales.as_mut_slice();
        for part in parts {
            let shape = part.shape;
            let (payload_here, payload_tail) =
                payload_rest.split_at_mut(shape.b3_payload_len(shape.rows));
            let (scale_here, scale_tail) = scale_rest.split_at_mut(shape.b3_scales_len(shape.rows));
            payload_rest = payload_tail;
            scale_rest = scale_tail;
            prepack::pack(part, payload_here, scale_here)?;
        }
        let tensor = cuda
            .upload_salt_v2_b3_uniform(rows, first.cols, first.planes, &payload, &scales)
            .map_err(backend_error)?;
        Ok(Arc::new(tensor))
    }

    /// Pack a routed-expert stack `routed` with the extra planes `planes` (of
    /// `extra`'s slot map) into one ragged resident tensor -- the rows of an expert
    /// with a slot carry its stack planes then its slot's, every other row the
    /// stack's -- followed by `tail` (the ternary shared expert, at the stack's
    /// planes), rows in that order. The grouped expert GEMVs read each row's
    /// plane-tiles from the allocation map, so the result runs on the same kernels
    /// as [`upload_stacked`]'s.
    fn upload_expert_stack(
        cuda: &CudaBackend,
        routed: &Qwen4TernaryTensor,
        extra: &Qwen4ExpertExtraPlanes,
        planes: &Qwen4TernaryTensor,
        tail: &[&Qwen4TernaryTensor],
    ) -> Result<Arc<SaltV2ResidentTensor>, NnError> {
        let stack = extra.stack_shape(routed, planes)?;
        let map = &extra.slots;
        if tail
            .iter()
            .any(|part| part.shape.cols != stack.cols || part.shape.planes != stack.base_planes)
        {
            return Err(backend_error(
                "the shared expert disagrees with the routed stack on width or planes",
            ));
        }
        let tail_rows: usize = tail.iter().map(|part| part.shape.rows).sum();
        let base = routed.shape;
        let mut payload = vec![0u8; stack.b3_payload_len(map) + base.b3_payload_len(tail_rows)];
        let mut scales = vec![0u16; stack.b3_scales_len(map) + base.b3_scales_len(tail_rows)];
        let mut chunks = Vec::with_capacity(stack.experts);
        let mut payload_rest = payload.as_mut_slice();
        let mut scale_rest = scales.as_mut_slice();
        for expert in 0..stack.experts {
            let (bytes, entries) = expert_b3_lens(stack, map, expert);
            let (payload_here, payload_tail) = payload_rest.split_at_mut(bytes);
            let (scale_here, scale_tail) = scale_rest.split_at_mut(entries);
            payload_rest = payload_tail;
            scale_rest = scale_tail;
            chunks.push((expert, payload_here, scale_here));
        }
        chunks
            .into_par_iter()
            .try_for_each(|(expert, payload, scales)| {
                pack_expert_b3_into(
                    stack,
                    map,
                    (&routed.trits_d2, &routed.scales),
                    (&planes.trits_d2, &planes.scales),
                    expert,
                    payload,
                    scales,
                )
            })
            .map_err(backend_error)?;
        for part in tail {
            let shape = part.shape;
            let (payload_here, payload_tail) =
                payload_rest.split_at_mut(shape.b3_payload_len(shape.rows));
            let (scale_here, scale_tail) = scale_rest.split_at_mut(shape.b3_scales_len(shape.rows));
            payload_rest = payload_tail;
            scale_rest = scale_tail;
            pack_d2_planes_b3_into(
                shape,
                &part.trits_d2,
                &part.scales,
                0,
                shape.rows,
                payload_here,
                scale_here,
            )
            .map_err(backend_error)?;
        }
        let mut row_planes = ragged_row_planes(stack, map);
        row_planes.resize(row_planes.len() + tail_rows, stack.base_planes as u8);
        let tensor = cuda
            .upload_salt_v2_b3_row_planes(stack.cols, &row_planes, &payload, &scales)
            .map_err(backend_error)?;
        Ok(Arc::new(tensor))
    }

    fn upload_q8(
        cuda: &CudaBackend,
        parts: &[&Qwen4Q8Tensor],
    ) -> Result<Arc<tritium_cuda::Qwen4Q8ResidentTensor>, NnError> {
        let cols = parts
            .first()
            .ok_or_else(|| backend_error("empty stack"))?
            .cols;
        if parts.iter().any(|part| part.cols != cols) {
            return Err(backend_error("stacked Q8_0 tensors disagree on width"));
        }
        let rows = parts.iter().map(|part| part.rows).sum();
        let codes: Vec<u8> = parts.iter().flat_map(|part| part.code_bytes()).collect();
        let scales: Vec<u16> = parts
            .iter()
            .flat_map(|part| part.scales.iter().copied())
            .collect();
        cuda.upload_qwen4_q8(rows, cols, &codes, &scales)
            .map(Arc::new)
            .map_err(backend_error)
    }

    fn upload_linear(
        cuda: &CudaBackend,
        linear: &Qwen4Linear,
    ) -> Result<Qwen4ResidentLinear, NnError> {
        Ok(match linear {
            Qwen4Linear::Ternary(tensor) => {
                Qwen4ResidentLinear::Ternary(upload_stacked(cuda, &[tensor])?)
            }
            Qwen4Linear::Q8(tensor) => Qwen4ResidentLinear::Q8(upload_q8(cuda, &[tensor])?),
        })
    }

    struct HostHyper {
        norm: Vec<f32>,
        down: Vec<u16>,
        up: Vec<u16>,
        inject: Option<Vec<u16>>,
    }

    impl HostHyper {
        fn spec(&self) -> Qwen4ResidentHyperSpec<'_> {
            Qwen4ResidentHyperSpec {
                norm: &self.norm,
                down: &self.down,
                up: &self.up,
                inject: self.inject.as_deref(),
            }
        }
    }

    enum HostMixer {
        DeltaNet {
            qkv: Qwen4ResidentLinear,
            z: Qwen4ResidentLinear,
            ba: Vec<u16>,
            out: Qwen4ResidentLinear,
            conv_weight: Vec<f32>,
            norm_weight: Vec<f32>,
            dt_bias: Vec<f32>,
            a_log: Vec<f32>,
        },
        Attention {
            q: Qwen4ResidentLinear,
            k: Qwen4ResidentLinear,
            v: Qwen4ResidentLinear,
            o: Qwen4ResidentLinear,
            q_norm: Vec<f32>,
            k_norm: Vec<f32>,
        },
    }

    /// One attention layer's QSA indexer (`self_attn.indexer.*`).
    struct HostIndexer {
        qk_proj: Vec<u16>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    }

    struct HostLayer {
        attn_hc: HostHyper,
        mixer: HostMixer,
        mlp_hc: HostHyper,
        router: Vec<u16>,
        gate_up: Arc<SaltV2ResidentTensor>,
        down: Arc<SaltV2ResidentTensor>,
        shared: Option<Qwen4ResidentSharedExpert>,
        corrections: Vec<tritium_cuda::Qwen4ResidentCorrection>,
    }

    struct HostPle {
        layer: usize,
        kv_proj: Vec<u16>,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv_weight: Vec<f32>,
    }

    /// The token embedding table kept on the host as bf16 bits.
    struct HostEmbedding {
        bits: Vec<u16>,
        hidden: usize,
    }

    /// Per-token PLE state on the host: the hasher, the table and the last
    /// `ngram_size - 1` raw token ids.
    struct HostPleRows {
        hasher: Qwen4PleNgramHasher,
        table: Box<dyn Qwen4PleEmbeddingTable>,
        context: Vec<i64>,
        rows: Vec<u64>,
    }

    /// A Qwen4 ternary checkpoint resident on one CUDA device, with the host-side
    /// embedding and PLE gathers.
    pub struct Qwen4TernaryResident {
        executor: Qwen4Resident,
        embedding: HostEmbedding,
        ple: Option<HostPleRows>,
        vocab: u32,
        scratch: Vec<f32>,
        ple_scratch: Vec<f32>,
    }

    impl std::fmt::Debug for Qwen4TernaryResident {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("Qwen4TernaryResident")
                .field("executor", &self.executor)
                .finish_non_exhaustive()
        }
    }

    impl Qwen4TernaryResident {
        /// Load `checkpoint` onto `cuda`, with `table` as the PLE n-gram table
        /// (exact: [`Qwen4TernaryCheckpoint::ple_table`]).
        ///
        /// # Errors
        /// Any read, shape, packing or device error.
        pub fn load(
            checkpoint: &Qwen4TernaryCheckpoint,
            cuda: &CudaBackend,
            table: Option<Box<dyn Qwen4PleEmbeddingTable>>,
            options: &Qwen4ResidentLoadOptions,
        ) -> Result<Self, NnError> {
            Self::load_with(checkpoint, cuda, table, options, false)
        }

        /// [`Self::load`] with QSA attention: every attention layer's indexer
        /// (`self_attn.indexer.*`) selects the tokens each query attends to, so
        /// `options.max_context` may exceed the indexer budget, up to
        /// `max_position_embeddings` (device memory permitting: the KV cache is
        /// f32, 4 KiB per token per attention layer at the 35B geometry). Contexts
        /// within `budget + compress_ratio - 1` select every token and match
        /// [`Self::load`]'s dense attention.
        ///
        /// # Errors
        /// As [`Self::load`]; also a checkpoint without the indexer tensors.
        pub fn load_qsa(
            checkpoint: &Qwen4TernaryCheckpoint,
            cuda: &CudaBackend,
            table: Option<Box<dyn Qwen4PleEmbeddingTable>>,
            options: &Qwen4ResidentLoadOptions,
        ) -> Result<Self, NnError> {
            Self::load_with(checkpoint, cuda, table, options, true)
        }

        #[allow(clippy::too_many_lines)]
        fn load_with(
            checkpoint: &Qwen4TernaryCheckpoint,
            cuda: &CudaBackend,
            table: Option<Box<dyn Qwen4PleEmbeddingTable>>,
            options: &Qwen4ResidentLoadOptions,
            qsa: bool,
        ) -> Result<Self, NnError> {
            let text = checkpoint.text();
            let h = text.hidden_size as usize;
            let c = text.hyper_connection.hc_count as usize;
            let r = text.hyper_connection.hc_lowrank as usize;
            let ch = c * h;
            let vocab = text.vocab_size as usize;
            let experts = text.moe.num_experts as usize;
            let inter = text.moe.moe_intermediate_size as usize;
            if text.moe.shared_expert_intermediate_size as usize != inter
                || !text.moe.norm_topk_prob
            {
                return Err(NnError::MissingConfig(
                    "the resident executor stacks the shared expert with the routed ones: it needs \
                     equal intermediate widths and renormalised top-k"
                        .into(),
                ));
            }
            let dn = &text.delta_net;
            let key_width = (dn.num_key_heads * dn.key_head_dim) as usize;
            let value_heads = dn.num_value_heads as usize;
            let value_width = value_heads * dn.value_head_dim as usize;
            let conv_width = 2 * key_width + value_width;
            let kernel = dn.conv_kernel_dim as usize;
            let fa = &text.full_attention;
            let head_dim = fa.head_dim as usize;
            let query_width = fa.num_heads as usize * head_dim;
            let kv_width = fa.num_key_value_heads as usize * head_dim;
            let layer_count = options
                .layers
                .unwrap_or(text.layer_types.len())
                .min(text.layer_types.len());
            let max_context = if qsa {
                options
                    .max_context
                    .min(text.max_position_embeddings as usize)
            } else {
                options.max_context.min(text.indexer.budget as usize)
            };
            let index_heads = text.indexer.n_heads as usize;
            let index_dim = text.indexer.head_dim as usize;
            if qsa && text.indexer.kv_heads != 1 {
                return Err(NnError::MissingConfig(format!(
                    "the resident QSA indexer has one key head; the config has {}",
                    text.indexer.kv_heads
                )));
            }
            let indexers = if qsa {
                (0..layer_count)
                    .map(|index| {
                        if is_deltanet(text, index) {
                            return Ok(None);
                        }
                        Ok(Some(HostIndexer {
                            qk_proj: checkpoint.layer_bf16(
                                index,
                                "self_attn.indexer.index_qk_proj.weight",
                                &[(index_heads + 1) * index_dim, h],
                            )?,
                            q_norm: checkpoint.layer_f32(
                                index,
                                "self_attn.indexer.q_layernorm.weight",
                                &[index_dim],
                            )?,
                            k_norm: checkpoint.layer_f32(
                                index,
                                "self_attn.indexer.k_layernorm.weight",
                                &[index_dim],
                            )?,
                        }))
                    })
                    .collect::<Result<Vec<_>, NnError>>()?
            } else {
                Vec::new()
            };

            let hyper = |layer: usize, which: &str| -> Result<HostHyper, NnError> {
                let prefix = format!("{which}.");
                Ok(HostHyper {
                    norm: checkpoint.layer_f32(layer, &format!("{prefix}hc_norm.weight"), &[ch])?,
                    down: checkpoint.layer_bf16(
                        layer,
                        &format!("{prefix}input_mix_weight_down.weight"),
                        &[r, ch],
                    )?,
                    up: checkpoint.layer_bf16(
                        layer,
                        &format!("{prefix}input_mix_weight_up.weight"),
                        &[ch, r],
                    )?,
                    inject: Some(checkpoint.layer_bf16(
                        layer,
                        &format!("{prefix}block_inject_weight.weight"),
                        &[c, ch],
                    )?),
                })
            };

            let prepacked = prepack::Reader::selected(checkpoint, layer_count)?;
            let mut layers = Vec::with_capacity(layer_count);
            let mut layer_rotations = Vec::with_capacity(layer_count);
            for index in 0..layer_count {
                layer_rotations.push(site_rotations(checkpoint, index, is_deltanet(text, index))?);
                let ternary = |stem: &str, rows: usize, cols: usize| {
                    checkpoint
                        .linear(index, stem, rows, cols)
                        .and_then(|tensor| upload_linear(cuda, &tensor))
                };
                let mixer = if is_deltanet(text, index) {
                    let mut ba = checkpoint.layer_bf16(
                        index,
                        "linear_attn.in_proj_b.weight",
                        &[value_heads, h],
                    )?;
                    ba.extend(checkpoint.layer_bf16(
                        index,
                        "linear_attn.in_proj_a.weight",
                        &[value_heads, h],
                    )?);
                    HostMixer::DeltaNet {
                        qkv: ternary("linear_attn.in_proj_qkv.weight", conv_width, h)?,
                        z: ternary("linear_attn.in_proj_z.weight", value_width, h)?,
                        ba,
                        out: ternary("linear_attn.out_proj.weight", h, value_width)?,
                        conv_weight: checkpoint.layer_f32(
                            index,
                            "linear_attn.conv1d.weight",
                            &[conv_width, 1, kernel],
                        )?,
                        norm_weight: checkpoint.layer_f32(
                            index,
                            "linear_attn.norm.weight",
                            &[dn.value_head_dim as usize],
                        )?,
                        dt_bias: checkpoint.layer_f32(
                            index,
                            "linear_attn.dt_bias",
                            &[value_heads],
                        )?,
                        a_log: checkpoint.layer_f32(index, "linear_attn.A_log", &[value_heads])?,
                    }
                } else {
                    HostMixer::Attention {
                        q: ternary("self_attn.q_proj.weight", 2 * query_width, h)?,
                        k: ternary("self_attn.k_proj.weight", kv_width, h)?,
                        v: ternary("self_attn.v_proj.weight", kv_width, h)?,
                        o: ternary("self_attn.o_proj.weight", h, query_width)?,
                        q_norm: checkpoint.layer_f32(
                            index,
                            "self_attn.q_norm.weight",
                            &[head_dim],
                        )?,
                        k_norm: checkpoint.layer_f32(
                            index,
                            "self_attn.k_norm.weight",
                            &[head_dim],
                        )?,
                    }
                };
                // The shared expert joins the routed stack as its last expert, or
                // (Q8_0 checkpoints) runs as its own gate|up and down tensors.
                let shared_gate =
                    checkpoint.linear(index, "mlp.shared_expert.gate_proj.weight", inter, h)?;
                let shared_up =
                    checkpoint.linear(index, "mlp.shared_expert.up_proj.weight", inter, h)?;
                let shared_down =
                    checkpoint.linear(index, "mlp.shared_expert.down_proj.weight", h, inter)?;
                let extra = checkpoint.expert_extra_planes(index)?;
                let stack = |slot: usize,
                             rows: usize,
                             cols: usize,
                             tail: &[&Qwen4TernaryTensor]|
                 -> Result<Arc<SaltV2ResidentTensor>, NnError> {
                    if let Some(image) = &prepacked {
                        let shape = prepack::shape(slot);
                        if !tail.is_empty() || (rows, cols) != (shape.rows, shape.cols) {
                            return Err(backend_error("incompatible prepacked expert geometry"));
                        }
                        let (payload, scales) = image.tensor(index, slot)?;
                        let tensor = cuda
                            .upload_salt_v2_b3_uniform(rows, cols, shape.planes, &payload, &scales)
                            .map_err(backend_error)?;
                        return Ok(Arc::new(tensor));
                    }
                    let stem = EXPERT_STEMS[slot];
                    let routed = checkpoint.ternary(index, stem, rows, cols)?;
                    match extra
                        .as_ref()
                        .and_then(|extra| extra.projection(stem).map(|planes| (extra, planes)))
                    {
                        Some((extra, planes)) => {
                            upload_expert_stack(cuda, &routed, extra, planes, tail)
                        }
                        None => {
                            let mut parts = vec![&routed];
                            parts.extend_from_slice(tail);
                            upload_stacked(cuda, &parts)
                        }
                    }
                };
                let (gate_up, down, shared) = match (&shared_gate, &shared_up, &shared_down) {
                    (
                        Qwen4Linear::Ternary(gate),
                        Qwen4Linear::Ternary(up),
                        Qwen4Linear::Ternary(shared_down),
                    ) => (
                        stack(0, experts * 2 * inter, h, &[gate, up])?,
                        stack(1, experts * h, inter, &[shared_down])?,
                        None,
                    ),
                    (Qwen4Linear::Q8(gate), Qwen4Linear::Q8(up), Qwen4Linear::Q8(shared_down)) => (
                        stack(0, experts * 2 * inter, h, &[])?,
                        stack(1, experts * h, inter, &[])?,
                        Some(Qwen4ResidentSharedExpert {
                            gate_up: upload_q8(cuda, &[gate, up])?,
                            down: upload_q8(cuda, &[shared_down])?,
                        }),
                    ),
                    _ => {
                        return Err(NnError::MissingTensor(format!(
                            "layer {index}: the shared expert's projections must all be ternary \
                             or all Q8_0"
                        )));
                    }
                };
                let mut router = checkpoint.layer_bf16(index, "mlp.gate.weight", &[experts, h])?;
                router.extend(checkpoint.layer_bf16(
                    index,
                    "mlp.shared_expert_gate.weight",
                    &[1, h],
                )?);
                layers.push(HostLayer {
                    attn_hc: hyper(index, "attn_hyper_connection")?,
                    mixer,
                    mlp_hc: hyper(index, "mlp_hyper_connection")?,
                    router,
                    gate_up,
                    down,
                    shared,
                    corrections: lowrank::resident_corrections(checkpoint, cuda, index)?,
                });
            }

            // PLE (one module supported, at most).
            let ple_config = text.ple.as_ref();
            let ple_layers: Vec<usize> = (0..layer_count)
                .filter(|&index| {
                    ple_config.is_some_and(|ple| ple.ple_index_for_layer(index).is_some())
                })
                .collect();
            if ple_layers.len() > 1 {
                return Err(NnError::MissingConfig(
                    "the resident executor runs at most one PLE layer".into(),
                ));
            }
            let mut host_ple = None;
            let mut ple_rows = None;
            if let (Some(&layer), Some(config)) = (ple_layers.first(), ple_config) {
                let ple_index = config
                    .ple_index_for_layer(layer)
                    .ok_or_else(|| NnError::MissingConfig("PLE index".into()))?;
                let hasher = Qwen4PleNgramHasher::new(config, text.vocab_size, ple_index)?;
                let embed = config.embed_dim as usize;
                let heads = hasher.ngram_heads();
                // The checkpoint's own hashing constants must be the hasher's.
                let stored_multipliers = checkpoint.layer_i64(
                    layer,
                    "ple.ple_embedding.layer_multipliers",
                    &[config.ngram_size as usize],
                )?;
                let stored_sizes = checkpoint.layer_i64(
                    layer,
                    "ple.ple_embedding.ngram_heads_vocab_sizes",
                    &[heads],
                )?;
                let stored_offsets = checkpoint.layer_i64(
                    layer,
                    "ple.ple_embedding.ngram_heads_offsets",
                    &[heads],
                )?;
                if stored_multipliers != hasher.multipliers()
                    || stored_sizes != hasher.head_vocab_sizes()
                    || stored_offsets != hasher.head_offsets()
                {
                    return Err(NnError::MissingConfig(
                        "the checkpoint's PLE hashing constants disagree with the config".into(),
                    ));
                }
                let mut kv_proj =
                    checkpoint.layer_bf16(layer, "ple.key_proj.weight", &[ch, embed])?;
                kv_proj.extend(checkpoint.layer_bf16(
                    layer,
                    "ple.value_proj.weight",
                    &[h, embed],
                )?);
                let conv = config.conv_kernel_size as usize;
                host_ple = Some(HostPle {
                    layer,
                    kv_proj,
                    norm_key: checkpoint.layer_f32(layer, "ple.norm_key.weight", &[ch])?,
                    norm_query: checkpoint.layer_f32(layer, "ple.norm_query.weight", &[ch])?,
                    norm_conv: checkpoint.layer_f32(layer, "ple.norm_conv.weight", &[ch])?,
                    conv_weight: checkpoint.layer_f32(
                        layer,
                        "ple.conv1d.weight",
                        &[ch, 1, conv],
                    )?,
                });
                let table: Box<dyn Qwen4PleEmbeddingTable> = match table {
                    Some(table) => table,
                    None => Box::new(checkpoint.ple_table(layer, ple_index)?),
                };
                if table.rows() != hasher.padded_rows() || table.row_dim() * heads != embed {
                    return Err(NnError::Shape {
                        expected: hasher.padded_rows() as usize,
                        got: table.rows() as usize,
                    });
                }
                let context = vec![hasher.eos_token_id(); hasher.context_len()];
                ple_rows = Some(HostPleRows {
                    hasher,
                    table,
                    context,
                    rows: vec![0; heads],
                });
            }

            let final_mixer = HostHyper {
                norm: checkpoint.preserved_f32(
                    "model.language_model.hyper_connection_mixer.hc_norm.weight",
                    &[ch],
                )?,
                down: checkpoint.preserved_bf16(
                    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                    &[r, ch],
                )?,
                up: checkpoint.preserved_bf16(
                    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                    &[ch, r],
                )?,
                inject: None,
            };
            let lm_head = checkpoint.preserved_bf16("lm_head.weight", &[vocab, h])?;
            let embedding = HostEmbedding {
                bits: checkpoint
                    .preserved_bf16("model.language_model.embed_tokens.weight", &[vocab, h])?,
                hidden: h,
            };

            let spec = Qwen4ResidentSpec {
                hidden: h,
                hc_count: c,
                lowrank: r,
                vocab,
                rms_norm_eps: text.rms_norm_eps as f32,
                layers: layers
                    .iter()
                    .map(|layer| Qwen4ResidentLayerSpec {
                        attn_hc: layer.attn_hc.spec(),
                        mixer: match &layer.mixer {
                            HostMixer::DeltaNet {
                                qkv,
                                z,
                                ba,
                                out,
                                conv_weight,
                                norm_weight,
                                dt_bias,
                                a_log,
                            } => Qwen4ResidentMixerSpec::DeltaNet {
                                qkv: qkv.clone(),
                                z: z.clone(),
                                ba,
                                out: out.clone(),
                                conv_weight,
                                norm_weight,
                                dt_bias,
                                a_log,
                            },
                            HostMixer::Attention {
                                q,
                                k,
                                v,
                                o,
                                q_norm,
                                k_norm,
                            } => Qwen4ResidentMixerSpec::Attention {
                                q: q.clone(),
                                k: k.clone(),
                                v: v.clone(),
                                o: o.clone(),
                                q_norm,
                                k_norm,
                            },
                        },
                        mlp_hc: layer.mlp_hc.spec(),
                        router: &layer.router,
                        experts_gate_up: Arc::clone(&layer.gate_up),
                        experts_down: Arc::clone(&layer.down),
                        shared_expert: layer.shared.clone(),
                        lowrank_corrections: layer.corrections.clone(),
                    })
                    .collect(),
                final_mixer: final_mixer.spec(),
                lm_head: &lm_head,
                ple: host_ple.as_ref().map(|ple| Qwen4ResidentPleSpec {
                    layer: ple.layer,
                    embed_dim: ple_config.map_or(0, |config| config.embed_dim as usize),
                    kv_proj: &ple.kv_proj,
                    norm_key: &ple.norm_key,
                    norm_query: &ple.norm_query,
                    norm_conv: &ple.norm_conv,
                    conv_weight: &ple.conv_weight,
                    kernel: ple_config.map_or(0, |config| config.conv_kernel_size as usize),
                    dilation: ple_config.map_or(0, |config| config.conv_dilation() as usize),
                }),
                deltanet_key_heads: dn.num_key_heads as usize,
                deltanet_value_heads: value_heads,
                deltanet_key_head_dim: dn.key_head_dim as usize,
                deltanet_value_head_dim: dn.value_head_dim as usize,
                deltanet_conv_kernel: kernel,
                attention_heads: fa.num_heads as usize,
                attention_kv_heads: fa.num_key_value_heads as usize,
                attention_head_dim: head_dim,
                attention_rotary_dim: text.rope.rotary_dim as usize,
                rope_theta: text.rope.theta as f32,
                experts,
                top_k: text.moe.num_experts_per_tok as usize,
                expert_intermediate: inter,
                max_context,
                capture_layers: options.capture_layers,
            };
            let qsa_spec = qsa.then(|| Qwen4ResidentQsaSpec {
                heads: index_heads,
                head_dim: index_dim,
                budget: text.indexer.budget as usize,
                compress_ratio: text.indexer.compress_ratio as usize,
                indexers: indexers
                    .iter()
                    .map(|indexer| {
                        indexer.as_ref().map(|indexer| Qwen4ResidentIndexerSpec {
                            qk_proj: &indexer.qk_proj,
                            q_norm: &indexer.q_norm,
                            k_norm: &indexer.k_norm,
                        })
                    })
                    .collect(),
            });
            let build = Qwen4ResidentOptions {
                qsa: qsa_spec.as_ref(),
                rotations: &layer_rotations,
            };
            let executor = cuda
                .build_qwen4_resident_with(&spec, &build)
                .map_err(backend_error)?;
            let ple_dim = ple_config.map_or(0, |config| config.embed_dim as usize);
            Ok(Self {
                executor,
                embedding,
                ple: ple_rows,
                vocab: text.vocab_size,
                scratch: vec![0.0; h],
                ple_scratch: vec![0.0; ple_dim],
            })
        }

        /// Pin the 35B B3 table for fixed-length GPU generation.
        #[cfg(feature = "qwen4-feedback")]
        #[doc(hidden)]
        pub fn prepare_feedback(&mut self) -> Result<(), NnError> {
            let ple = self.ple.as_ref().ok_or_else(|| backend_error("no PLE"))?;
            let h = &ple.hasher;
            if h.context_len() != 2
                || h.ngram_heads() != 16
                || h.multipliers().len() != 3
                || ple.table.rows() != 160_003_584
                || ple.table.row_dim() != 128
            {
                return Err(backend_error("unsupported PLE geometry"));
            }
            let mut meta = h.multipliers().to_vec();
            meta.push(h.eos_token_id());
            meta.extend_from_slice(h.head_vocab_sizes());
            meta.extend_from_slice(h.head_offsets());
            self.executor
                .prepare_feedback(&self.embedding.bits, &meta, |dst| {
                    ple.table.copy_b3(dst).map_err(|e| e.to_string())
                })
                .map_err(backend_error)
        }

        /// Feed one seed and generate a fixed number of greedy predictions.
        #[cfg(feature = "qwen4-feedback")]
        #[doc(hidden)]
        pub fn feedback_steps(&mut self, seed: u32, count: usize) -> Result<Vec<u32>, NnError> {
            let ple = self.ple.as_mut().ok_or_else(|| backend_error("no PLE"))?;
            let history: [i64; 2] = ple.context.as_slice().try_into().map_err(backend_error)?;
            let ids = self
                .executor
                .feedback_steps(seed, history.map(|id| id as u32), count)
                .map_err(backend_error)?;
            for id in std::iter::once(seed).chain(ids.iter().copied().take(count - 1)) {
                ple.context.rotate_left(1);
                ple.context[1] = i64::from(id);
            }
            Ok(ids)
        }

        /// Replace the PLE n-gram table (for example with an in-memory one).
        ///
        /// # Errors
        /// The model has no PLE block, or the table's geometry differs.
        pub fn set_ple_table(
            &mut self,
            table: Box<dyn Qwen4PleEmbeddingTable>,
        ) -> Result<(), NnError> {
            let ple = self
                .ple
                .as_mut()
                .ok_or_else(|| NnError::MissingConfig("the model has no PLE block".into()))?;
            if table.rows() != ple.table.rows() || table.row_dim() != ple.table.row_dim() {
                return Err(NnError::Shape {
                    expected: ple.table.rows() as usize,
                    got: table.rows() as usize,
                });
            }
            #[cfg(feature = "qwen4-feedback")]
            self.executor.clear_feedback();
            ple.table = table;
            Ok(())
        }

        /// The device executor (graph toggle, profiling, layer capture).
        pub fn executor_mut(&mut self) -> &mut Qwen4Resident {
            &mut self.executor
        }

        /// The device executor.
        #[must_use]
        pub const fn executor(&self) -> &Qwen4Resident {
            &self.executor
        }

        /// Tokens consumed since the last reset.
        #[must_use]
        pub const fn position(&self) -> usize {
            self.executor.position()
        }

        /// Restore authenticated state and rebuild the PLE n-gram history.
        ///
        /// # Errors
        /// Rejects tokens outside the vocabulary or an incompatible device image.
        pub fn restore_sequence(&mut self, tokens: &[u32], state: &[u8]) -> Result<(), NnError> {
            if tokens.iter().any(|&t| t >= self.vocab) {
                return Err(NnError::Backend("invalid Qwen4 checkpoint tokens".into()));
            }
            self.executor
                .import_sequence(tokens.len(), state)
                .map_err(backend_error)?;
            if let Some(ple) = &mut self.ple {
                ple.context.fill(ple.hasher.eos_token_id());
                for (dst, &t) in ple.context.iter_mut().rev().zip(tokens.iter().rev()) {
                    *dst = i64::from(t);
                }
            }
            Ok(())
        }

        /// Start a new sequence.
        ///
        /// # Errors
        /// A device error.
        pub fn reset(&mut self) -> Result<(), NnError> {
            if let Some(ple) = &mut self.ple {
                ple.context.fill(ple.hasher.eos_token_id());
            }
            self.executor.reset().map_err(backend_error)
        }

        /// Gather `token`'s embedding row and PLE rows into the scratch buffers and
        /// advance the PLE token context.
        fn gather(&mut self, token: u32) -> Result<(), NnError> {
            if token >= self.vocab {
                return Err(NnError::Shape {
                    expected: self.vocab as usize,
                    got: token as usize,
                });
            }
            let h = self.embedding.hidden;
            let row = &self.embedding.bits[token as usize * h..(token as usize + 1) * h];
            for (out, &bits) in self.scratch.iter_mut().zip(row) {
                *out = bf16::from_bits(bits).to_f32();
            }
            if let Some(ple) = &mut self.ple {
                ple.hasher
                    .hash_tokens(&ple.context, &[i64::from(token)], &mut ple.rows)?;
                ple.table.gather_rows(&ple.rows, &mut self.ple_scratch)?;
                if !ple.context.is_empty() {
                    ple.context.rotate_left(1);
                    if let Some(last) = ple.context.last_mut() {
                        *last = i64::from(token);
                    }
                }
            }
            Ok(())
        }

        /// Consume `token` without computing logits.
        ///
        /// # Errors
        /// An out-of-vocabulary token, a full context, a table or device error.
        pub fn feed(&mut self, token: u32) -> Result<(), NnError> {
            self.gather(token)?;
            let ple = self.ple.as_ref().map(|_| self.ple_scratch.as_slice());
            self.executor
                .feed(&self.scratch, ple)
                .map_err(backend_error)
        }

        /// Consume `token` and return the greedy next token.
        ///
        /// # Errors
        /// As [`Self::feed`].
        pub fn step(&mut self, token: u32) -> Result<u32, NnError> {
            self.gather(token)?;
            let ple = self.ple.as_ref().map(|_| self.ple_scratch.as_slice());
            self.executor
                .step(&self.scratch, ple)
                .map_err(backend_error)
        }

        /// Consume `token` and return its logits.
        ///
        /// # Errors
        /// As [`Self::feed`].
        pub fn step_logits(&mut self, token: u32) -> Result<Vec<f32>, NnError> {
            self.gather(token)?;
            let ple = self.ple.as_ref().map(|_| self.ple_scratch.as_slice());
            self.executor
                .step_logits(&self.scratch, ple)
                .map_err(backend_error)
        }

        /// Consume `token` with a per-launch timing breakdown of the step.
        ///
        /// # Errors
        /// As [`Self::feed`].
        pub fn profile_step(
            &mut self,
            token: u32,
        ) -> Result<tritium_cuda::Qwen4ResidentProfile, NnError> {
            self.gather(token)?;
            let ple = self.ple.as_ref().map(|_| self.ple_scratch.as_slice());
            self.executor
                .profile_step(&self.scratch, ple)
                .map_err(backend_error)
        }

        /// Consume `tokens` without computing logits, in row-batched chunks when
        /// the executor supports them (bit-identical to feeding them one by one;
        /// `TRITIUM_QWEN4_BATCHED_PREFILL=0` feeds them one by one).
        ///
        /// # Errors
        /// As [`Self::feed`].
        pub fn feed_batch(&mut self, tokens: &[u32]) -> Result<(), NnError> {
            if !batched_prefill_enabled() || !self.executor.batched_prefill() {
                for &token in tokens {
                    self.feed(token)?;
                }
                return Ok(());
            }
            let (embeddings, ple_rows) = self.gather_rows(tokens)?;
            let ple = self.ple.as_ref().map(|_| ple_rows.as_slice());
            self.executor
                .feed_rows(&embeddings, ple)
                .map_err(backend_error)
        }

        /// Feed `tokens` (at most one prefill chunk) as one batched chunk with a
        /// per-launch timing breakdown.
        ///
        /// # Errors
        /// No batched prefill, more tokens than a chunk, or as [`Self::feed`].
        pub fn profile_prefill(
            &mut self,
            tokens: &[u32],
        ) -> Result<tritium_cuda::Qwen4ResidentProfile, NnError> {
            let (embeddings, ple_rows) = self.gather_rows(tokens)?;
            let ple = self.ple.as_ref().map(|_| ple_rows.as_slice());
            self.executor
                .profile_feed_rows(&embeddings, ple)
                .map_err(backend_error)
        }

        /// The `[n, H]` embedding rows and `[n, E]` PLE rows of `tokens` (empty
        /// without a PLE block), advancing the PLE n-gram context as feeding them
        /// would; what [`Qwen4Resident::feed_rows`] takes.
        ///
        /// # Errors
        /// An out-of-vocabulary token or a table error.
        pub fn gather_rows(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), NnError> {
            let h = self.embedding.hidden;
            let ple_dim = self.ple_scratch.len();
            let mut embeddings = Vec::with_capacity(tokens.len() * h);
            for &token in tokens {
                if token >= self.vocab {
                    return Err(NnError::Shape {
                        expected: self.vocab as usize,
                        got: token as usize,
                    });
                }
                let start = token as usize * h;
                embeddings.extend(
                    self.embedding.bits[start..start + h]
                        .iter()
                        .map(|&b| bf16::from_bits(b).to_f32()),
                );
            }
            let mut ple_rows = vec![0.; tokens.len() * ple_dim];
            if let Some(ple) = &mut self.ple
                && !tokens.is_empty()
            {
                let ids = tokens.iter().copied().map(i64::from).collect::<Vec<_>>();
                let mut rows = vec![0; tokens.len() * ple.rows.len()];
                ple.hasher.hash_tokens(&ple.context, &ids, &mut rows)?;
                ple.table.gather_rows(&rows, &mut ple_rows)?;
                let n = ple.context.len().min(tokens.len());
                ple.context.rotate_left(n);
                let start = ple.context.len() - n;
                ple.context[start..].copy_from_slice(&ids[ids.len() - n..]);
            }
            Ok((embeddings, ple_rows))
        }

        /// Experimental greedy block, for short-context MTP verification.
        /// Only rows preceding the first mismatch plus the pending input
        /// become permanent. On any error discard the request and reset.
        #[doc(hidden)]
        pub fn verify_chain(
            &mut self,
            tokens: &[u32],
            speculative: bool,
        ) -> Result<(Vec<u32>, Vec<f32>), NnError> {
            self.verify_impl(tokens, speculative, true)
        }

        /// Benchmark-only native MTP for greedy, dense-equivalent Qwen4.
        #[doc(hidden)]
        pub fn attach_mtp(
            &mut self,
            backend: &CudaBackend,
            path: &Path,
            compact: Option<&Path>,
        ) -> Result<(), NnError> {
            let draft = SafetensorsFile::open(path)?;
            let child = compact.map(SafetensorsFile::open).transpose()?;
            self.executor
                .attach_mtp(
                    backend,
                    &self.embedding.bits,
                    child.is_some(),
                    |key, ty, shape| {
                        let data = if ty == "BF16" {
                            draft.bytes(&format!("mtp.{key}"), ty, shape)
                        } else {
                            child
                                .as_ref()
                                .ok_or_else(|| {
                                    tritium_spec::BackendError::InvalidInput("missing P2".into())
                                })?
                                .bytes(key, ty, shape)
                        };
                        data.map_err(|e| tritium_spec::BackendError::InvalidInput(e.to_string()))
                    },
                )
                .map_err(backend_error)
        }

        /// Prime target and draft with shifted prefix pairs. The final
        /// prompt row stays on device for the first proposal.
        #[doc(hidden)]
        pub fn prefill_mtp(&mut self, prompt: &[u32]) -> Result<u32, NnError> {
            let (&last, body) = prompt
                .split_last()
                .ok_or_else(|| backend_error("empty MTP prompt"))?;
            if self.position() != 0 || prompt.len() >= self.executor.max_context() {
                return Err(backend_error("invalid MTP prompt position or length"));
            }
            for (chunk, shifted) in body.chunks(256).zip(prompt[1..].chunks(256)) {
                let (e, ple) = self.gather_rows(chunk)?;
                if self
                    .executor
                    .mtp_skip_old(&e, &ple, prompt.len())
                    .map_err(backend_error)?
                {
                    continue;
                }
                self.executor
                    .mtp_prefix(&e, &ple, shifted)
                    .map_err(backend_error)?;
            }
            Ok(self.verify_mtp(&[last])?[0])
        }

        /// Commit the pending input and just the matching draft prefix.
        #[doc(hidden)]
        pub fn verify_mtp(&mut self, tokens: &[u32]) -> Result<Vec<u32>, NnError> {
            self.verify_impl(tokens, tokens.len() > 1, false)
                .map(|(ids, _)| ids)
        }

        fn verify_impl(
            &mut self,
            tokens: &[u32],
            speculative: bool,
            readback: bool,
        ) -> Result<(Vec<u32>, Vec<f32>), NnError> {
            if !(1..=4).contains(&tokens.len()) || tokens.iter().any(|&t| t >= self.vocab) {
                return Err(NnError::Backend("invalid Qwen4 verification tokens".into()));
            }
            let saved = self
                .ple
                .as_ref()
                .filter(|_| speculative)
                .map(|p| p.context.clone());
            if speculative {
                self.executor.save_verify_state().map_err(backend_error)?;
            }
            let attempt = (|| {
                let (e, ple) = self.gather_rows(tokens)?;
                if readback {
                    self.executor.verify_rows(&e, &ple).map_err(backend_error)
                } else {
                    self.executor
                        .verify_device_rows(&e, &ple)
                        .map(|ids| (ids, Vec::new()))
                        .map_err(backend_error)
                }
            })();
            if !speculative {
                return attempt;
            }
            let keep = attempt.as_ref().map_or(0, |(ids, _)| {
                1 + tokens[1..]
                    .iter()
                    .zip(ids)
                    .take_while(|(a, b)| a == b)
                    .count()
            });
            let commit = keep == tokens.len();
            let replay_index = self.executor.needs_index_replay();
            if !commit && keep != 0 && !readback && !replay_index {
                self.executor
                    .repair_verify_prefix(keep)
                    .map_err(backend_error)?;
            } else {
                self.executor
                    .finish_verify_state(commit)
                    .map_err(backend_error)?;
            }
            if !commit {
                if let (Some(ple), Some(ctx)) = (&mut self.ple, saved) {
                    ple.context = ctx;
                }
                if keep != 0 {
                    if replay_index {
                        let (e, ple) = self.gather_rows(&tokens[..keep])?;
                        self.executor
                            .feed_device_hc(&e, &ple)
                            .map_err(backend_error)?;
                    } else if readback {
                        self.feed_batch(&tokens[..keep])?;
                    } else {
                        // Restore only the raw n-gram history. No table reads.
                        if let Some(ple) = &mut self.ple
                            && !ple.context.is_empty()
                        {
                            for &id in &tokens[..keep] {
                                ple.context.rotate_left(1);
                                if let Some(last) = ple.context.last_mut() {
                                    *last = i64::from(id);
                                }
                            }
                        }
                    }
                }
            }
            let (mut ids, mut states) = attempt?;
            ids.truncate(keep);
            states.truncate(keep * (states.len() / tokens.len()));
            Ok((ids, states))
        }

        /// Consume a prompt and return the greedy token after it.
        ///
        /// # Errors
        /// An empty prompt, or as [`Self::feed`].
        pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, NnError> {
            let (&last, body) = tokens.split_last().ok_or(NnError::Shape {
                expected: 1,
                got: 0,
            })?;
            self.feed_batch(body)?;
            self.step(last)
        }

        /// Consume a prompt and return the logits after its last token.
        ///
        /// # Errors
        /// As [`Self::prefill`].
        pub fn prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, NnError> {
            let (&last, body) = tokens.split_last().ok_or(NnError::Shape {
                expected: 1,
                got: 0,
            })?;
            self.feed_batch(body)?;
            self.step_logits(last)
        }

        /// Greedy-decode `count` tokens after `prompt` (from a reset state).
        ///
        /// # Errors
        /// As [`Self::prefill`].
        pub fn generate(&mut self, prompt: &[u32], count: usize) -> Result<Vec<u32>, NnError> {
            self.reset()?;
            let mut out = Vec::with_capacity(count);
            if count == 0 {
                return Ok(out);
            }
            let mut next = self.prefill(prompt)?;
            out.push(next);
            while out.len() < count {
                next = self.step(next)?;
                out.push(next);
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod q8_checkpoint_tests {
    use super::*;
    use serde_json::json;

    const CONFIG: &str = include_str!("../../tests/fixtures/qwen4-35b-a3b-config.json");

    fn safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                (*name).to_owned(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
            );
            offset += bytes.len();
        }
        let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
        header.resize(header.len().div_ceil(8) * 8, b' ');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        for (_, _, _, bytes) in tensors {
            out.extend(bytes);
        }
        std::fs::write(path, out).unwrap();
    }

    /// A one-layer checkpoint: `in_proj_z` as Q8_0, `out_proj` as 1-plane ternary.
    fn write(dir: &Path, extensions: Value) -> (Vec<i8>, Vec<u16>) {
        let source = dir.join("source");
        std::fs::create_dir_all(&source).unwrap();
        let mut config: Value = serde_json::from_str(CONFIG).unwrap();
        config["text_config"]["num_hidden_layers"] = json!(1);
        config["text_config"]["layer_types"] = json!(["linear_attention"]);
        config["text_config"]["ple_layer_ids"] = json!([]);
        std::fs::write(source.join("config.json"), config.to_string()).unwrap();
        let (rows, cols) = (4usize, 64usize);
        let codes: Vec<i8> = (0..rows * cols)
            .map(|i| i8::try_from(i % 255).unwrap_or(0).wrapping_sub(63))
            .collect();
        let scales: Vec<u16> = (0..rows * cols / 32)
            .map(|i| half::f16::from_f32(0.01 * (i + 1) as f32).to_bits())
            .collect();
        let p = "model.language_model.layers.0";
        safetensors(
            &dir.join("layer-00.safetensors"),
            &[
                (
                    &format!("{p}.linear_attn.in_proj_z.weight.q8_0"),
                    "I8",
                    vec![rows, cols],
                    codes.iter().map(|&c| c.cast_unsigned()).collect(),
                ),
                (
                    &format!("{p}.linear_attn.in_proj_z.weight.q8_0_scales"),
                    "F16",
                    vec![rows, cols / 32],
                    scales.iter().flat_map(|s| s.to_le_bytes()).collect(),
                ),
                (
                    &format!("{p}.linear_attn.out_proj.weight.trits_d2"),
                    "U8",
                    vec![1, rows, 256 / 4],
                    vec![0b0110_0110; rows * 64],
                ),
                (
                    &format!("{p}.linear_attn.out_proj.weight.scales"),
                    "F16",
                    vec![1, rows, 2],
                    half::f16::from_f32(0.5).to_le_bytes().repeat(rows * 2),
                ),
            ],
        );
        safetensors(&dir.join("preserved.safetensors"), &[]);
        std::fs::write(
            dir.join("tritium-ternary.json"),
            json!({
                "format": QWEN4_TERNARY_FORMAT,
                "source": source.to_str().unwrap(),
                "group_size": 128,
                "scale_dtype": "float16",
                "planes": 1,
                "extensions": extensions,
            })
            .to_string(),
        )
        .unwrap();
        (codes, scales)
    }

    #[test]
    fn ple_t2_file_gathers_in_requested_order_and_refuses_corrupt_records() {
        let dir = std::env::temp_dir().join(format!("qwen4-ple-t2-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(ple_t2::FILE);
        let mut record = vec![0x55; 68]; // zero trits on both planes
        record[64..].copy_from_slice(&[0, 0x40, 0, 0x38]); // 2, 0.5
        let mut data = record.clone();
        record[0] = 0b01_10_01_00;
        record[32] = 0b10_00_01_10;
        record[63] = 0b00_01_01_01;
        data.extend(&record);
        let write_data = |bytes: &[u8]| {
            safetensors(&path, &[("ple_t2_rows", "U8", vec![2, 68], bytes.to_vec())]);
        };
        write_data(&data);
        let table = Qwen4PleShardTable::open_t2(&dir, 2, ple_t2::Codec::D2).unwrap();
        let mut out = [f32::NAN; 384];
        table.gather_rows(&[1, 0, 1], &mut out).unwrap();
        assert_eq!(&out[..4], &[-1.5, 0., 1.5, 0.5]);
        assert_eq!(out[127], -0.5);
        assert_eq!(&out[..128], &out[256..]);
        assert_eq!(&out[128..256], &[0.; 128]);
        assert!(table.gather_rows(&[2], &mut out[..128]).is_err());
        assert!(table.gather_rows(&[1], &mut out[..127]).is_err());
        assert!(Qwen4PleShardTable::open_t2(&dir, 1, ple_t2::Codec::D2).is_err());
        drop(table);
        for (index, bad) in [(0, 0xff), (63, 0x57), (65, 0x7c), (67, 0x7e)] {
            let mut broken = data.clone();
            broken[index] = bad;
            write_data(&broken);
            let table = Qwen4PleShardTable::open_t2(&dir, 2, ple_t2::Codec::D2).unwrap();
            assert!(table.gather_rows(&[0], &mut out[..128]).is_err());
        }
        write_data(&data[..135]);
        assert!(Qwen4PleShardTable::open_t2(&dir, 2, ple_t2::Codec::D2).is_err());
        write_data(&data);
        let len = path.metadata().unwrap().len();
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len - 1)
            .unwrap();
        assert!(Qwen4PleShardTable::open_t2(&dir, 2, ple_t2::Codec::D2).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ple_t2_b3_gathers_canonical_salt_and_refuses_aliases() {
        use tritium_format::salt_v2::{pack_b3, unpack_d2};
        let dir = std::env::temp_dir().join(format!("qwen4-b3-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(ple_t2::FILE);
        let mut bytes = vec![];
        for v in [0x24, 0x55, 0xaa, 0x00] {
            bytes.extend(pack_b3(&unpack_d2(&[v; 32], 128).unwrap()).unwrap());
            if bytes.len() == 52 || bytes.len() == 108 {
                bytes.extend([0, 60, 0, 56]);
            }
        }
        let write = |data: &[u8]| {
            safetensors(
                &path,
                &[("ple_t2_b3_rows", "U8", vec![2, 56], data.to_vec())],
            )
        };
        write(&bytes);
        let open = || Qwen4PleShardTable::open_t2(&dir, 2, ple_t2::Codec::B3);
        assert!(Qwen4PleShardTable::open_t2(&dir, 2, ple_t2::Codec::D2).is_err());
        let mut out = [0f32; 384];
        let table = open().unwrap();
        table.gather_rows(&[1, 0, 1], &mut out).unwrap();
        assert_eq!(&out[..128], &[0.5; 128]);
        assert_eq!(&out[128..132], &[-1., 0., 1., -1.]);
        assert_eq!(&out[..128], &out[256..]);
        // A prompt may repeat a row across chunks, and the serving path
        // must never return an earlier cached value after truncation.
        let ids: Vec<_> = (0..8193).map(|i| i % 2).collect();
        let mut repeated = vec![0.; ids.len() * 128];
        table.gather_rows(&ids, &mut repeated).unwrap();
        for (i, actual) in repeated.as_chunks::<128>().0.iter().enumerate() {
            assert_eq!(
                actual,
                if i % 2 == 0 {
                    &out[128..256]
                } else {
                    &out[..128]
                }
            );
        }
        write(&bytes[..111]);
        assert!(table.gather_rows(&[0], &mut out[..128]).is_err());
        drop(table);
        for (i, v) in [
            (0, 243),
            (26, 255),
            (25, 0),
            (51, 242),
            (53, 0x7c),
            (55, 0xfc),
        ] {
            let mut bad = bytes.clone();
            bad[i] = v;
            write(&bad);
            assert!(open().unwrap().gather_rows(&[0], &mut out[..128]).is_err());
        }
        write(&bytes[..111]);
        assert!(open().is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ple_t2_requires_an_explicit_matching_extension() {
        let dir = std::env::temp_dir().join(format!("qwen4-t2-ext-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        write(&dir, json!([QWEN4_Q8_EXTENSION, QWEN4_PLE_T2_EXTENSION]));
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        safetensors(&dir.join(ple_t2::FILE), &[]);
        // This fixture has no PLE layer, even with a table present.
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        write(&dir, json!([QWEN4_Q8_EXTENSION]));
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn q8_and_ternary_linears_read_side_by_side() {
        let dir = std::env::temp_dir().join(format!("qwen4-q8-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (codes, scales) = write(&dir, json!([QWEN4_Q8_EXTENSION]));
        let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
        assert!(checkpoint.is_q8(0, "linear_attn.in_proj_z.weight"));
        assert!(!checkpoint.is_q8(0, "linear_attn.out_proj.weight"));
        let Qwen4Linear::Q8(z) = checkpoint
            .linear(0, "linear_attn.in_proj_z.weight", 4, 64)
            .unwrap()
        else {
            panic!("in_proj_z should be Q8_0");
        };
        assert_eq!(
            (z.codes.as_slice(), z.scales.as_slice()),
            (&codes[..], &scales[..])
        );
        let dense = z.dequantize();
        for (index, value) in dense.iter().enumerate() {
            let d = half::f16::from_bits(scales[index / 32]).to_f32();
            assert_eq!(*value, f32::from(codes[index]) * d);
        }
        assert_eq!(z.code_bytes()[1], codes[1].cast_unsigned());
        // The wrong geometry is refused.
        assert!(
            checkpoint
                .q8(0, "linear_attn.in_proj_z.weight", 4, 32)
                .is_err()
        );
        let Qwen4Linear::Ternary(out) = checkpoint
            .linear(0, "linear_attn.out_proj.weight", 4, 256)
            .unwrap()
        else {
            panic!("out_proj should be ternary");
        };
        // Slots LSB first: code 0b10 (+1), then 0b01 (0): w = 0.5, 0, 0.5, 0, ...
        let weights = out.dequantize().unwrap();
        assert_eq!(&weights[..4], &[0.5, 0.0, 0.5, 0.0]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn distilled_dense_tensors_are_read_from_the_layer_file() {
        let dir = std::env::temp_dir().join(format!("qwen4-distilled-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write(
            &dir,
            json!([QWEN4_Q8_EXTENSION, QWEN4_DISTILLED_DENSE_EXTENSION]),
        );
        // A trained router, stored in the layer file as every bf16 tensor is.
        let router: Vec<u16> = (0..4 * 8)
            .map(|i| half::bf16::from_f32(0.25 * i as f32 - 3.0).to_bits())
            .collect();
        safetensors(
            &dir.join("layer-00.safetensors"),
            &[(
                "model.language_model.layers.0.mlp.gate.weight",
                "BF16",
                vec![4, 8],
                router.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )],
        );
        let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
        assert_eq!(
            checkpoint
                .layer_bf16(0, "mlp.gate.weight", &[4, 8])
                .unwrap(),
            router
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unknown_extensions_are_refused() {
        let dir = std::env::temp_dir().join(format!("qwen4-q8-ext-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write(&dir, json!([QWEN4_Q8_EXTENSION, "something-newer"]));
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod expert_extra_planes_tests {
    use super::*;
    use serde_json::json;

    const CONFIG: &str = include_str!("../../tests/fixtures/qwen4-35b-a3b-config.json");
    const EXPERTS: usize = 4;
    const H: usize = 256;
    const INTER: usize = 256;
    const HOT: [u32; 2] = [1, 3];

    type Tensors = Vec<(String, &'static str, Vec<usize>, Vec<u8>)>;

    fn safetensors(path: &Path, tensors: &Tensors) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
            );
            offset += bytes.len();
        }
        let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
        header.resize(header.len().div_ceil(8) * 8, b' ');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        for (_, _, _, bytes) in tensors {
            out.extend(bytes);
        }
        std::fs::write(path, out).unwrap();
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    /// `[planes, lead.., cols]` D2 planes at `<stem>.trits_d2` / `.scales`.
    fn planes(tensors: &mut Tensors, state: &mut u64, stem: &str, dims: &[usize], cols: usize) {
        let count: usize = dims.iter().product();
        let trits = (0..count * cols / 4)
            .map(|_| {
                (0..4).fold(0u8, |byte, pair| {
                    byte | (((lcg(state) % 3) as u8) << (pair * 2))
                })
            })
            .collect();
        let scales = (0..count * cols / 128)
            .flat_map(|_| {
                half::f16::from_f32((lcg(state) % 1000) as f32 / 8192.0 + 0.01)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let mut trit_shape = dims.to_vec();
        let mut scale_shape = dims.to_vec();
        trit_shape.push(cols / 4);
        scale_shape.push(cols / 128);
        tensors.push((format!("{stem}.trits_d2"), "U8", trit_shape, trits));
        tensors.push((format!("{stem}.scales"), "F16", scale_shape, scales));
    }

    /// A one-layer, 4-expert checkpoint at 2 planes whose experts `HOT` carry one
    /// extra plane; `edit` adjusts the manifest and the layer's tensors.
    fn write(dir: &Path, edit: impl FnOnce(&mut Value, &mut Tensors)) {
        let source = dir.join("source");
        std::fs::create_dir_all(&source).unwrap();
        let mut config: Value = serde_json::from_str(CONFIG).unwrap();
        let text = &mut config["text_config"];
        for (key, value) in [
            ("num_hidden_layers", json!(1)),
            ("layer_types", json!(["linear_attention"])),
            ("ple_layer_ids", json!([])),
            ("hidden_size", json!(H)),
            ("num_experts", json!(EXPERTS)),
            ("num_experts_per_tok", json!(2)),
            ("moe_intermediate_size", json!(INTER)),
            ("shared_expert_intermediate_size", json!(INTER)),
        ] {
            text[key] = value;
        }
        std::fs::write(source.join("config.json"), config.to_string()).unwrap();
        let mut state = 7u64;
        let p = "model.language_model.layers.0.mlp";
        let mut tensors = Tensors::new();
        planes(
            &mut tensors,
            &mut state,
            &format!("{p}.experts.gate_up_proj"),
            &[2, EXPERTS, 2 * INTER],
            H,
        );
        planes(
            &mut tensors,
            &mut state,
            &format!("{p}.experts.down_proj"),
            &[2, EXPERTS, H],
            INTER,
        );
        planes(
            &mut tensors,
            &mut state,
            &format!("{p}.experts.gate_up_proj.extra_plane"),
            &[1, HOT.len(), 2 * INTER],
            H,
        );
        planes(
            &mut tensors,
            &mut state,
            &format!("{p}.experts.down_proj.extra_plane"),
            &[1, HOT.len(), H],
            INTER,
        );
        planes(
            &mut tensors,
            &mut state,
            &format!("{p}.shared_expert.down_proj.weight"),
            &[2, H],
            INTER,
        );
        let slots: [i32; EXPERTS] = [-1, 0, -1, 1];
        tensors.push((
            format!("{p}.experts.extra_plane_slots"),
            "I32",
            vec![EXPERTS],
            slots.iter().flat_map(|slot| slot.to_le_bytes()).collect(),
        ));
        let mut manifest = json!({
            "format": QWEN4_TERNARY_FORMAT,
            "source": source.to_str().unwrap(),
            "group_size": 128,
            "scale_dtype": "float16",
            "planes": 2,
            "extensions": [QWEN4_EXPERT_EXTRA_PLANES_EXTENSION],
            "expert_extra_planes": {"planes": 1, "experts_by_layer": [HOT]},
        });
        edit(&mut manifest, &mut tensors);
        safetensors(&dir.join("layer-00.safetensors"), &tensors);
        safetensors(&dir.join("preserved.safetensors"), &Tensors::new());
        std::fs::write(dir.join("tritium-ternary.json"), manifest.to_string()).unwrap();
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen4-extra-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn extra_planes_read_and_fold_into_their_experts() {
        let dir = scratch("read");
        write(&dir, |_, _| {});
        let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
        assert_eq!(checkpoint.extra_plane_experts(0), HOT);
        assert_eq!(checkpoint.extra_plane_experts(1), &[] as &[u32]);
        let extra = checkpoint.expert_extra_planes(0).unwrap().unwrap();
        assert_eq!(extra.slots.experts(), HOT);
        assert_eq!(
            (extra.gate_up.shape.planes, extra.gate_up.shape.rows),
            (1, HOT.len() * 2 * INTER)
        );
        for (stem, rows, cols) in [
            ("mlp.experts.gate_up_proj", 2 * INTER, H),
            ("mlp.experts.down_proj", H, INTER),
        ] {
            let base = checkpoint.ternary(0, stem, EXPERTS * rows, cols).unwrap();
            let plain = base.dequantize().unwrap();
            let planes = extra.projection(stem).unwrap();
            let added = planes.dequantize().unwrap();
            let folded = checkpoint
                .dequantize_linear(0, stem, EXPERTS * rows, cols)
                .unwrap();
            let per_expert = rows * cols;
            for expert in 0..EXPERTS {
                let range = expert * per_expert..(expert + 1) * per_expert;
                match extra.slots.slot(expert) {
                    // A cold expert is its stack planes, bit for bit.
                    None => assert_eq!(folded[range.clone()], plain[range]),
                    // A hot one adds its slot's plane in f32 after the stack's:
                    // the same bits as summing the two dequantizations.
                    Some(slot) => {
                        let want: Vec<f32> = plain[range.clone()]
                            .iter()
                            .zip(&added[slot * per_expert..(slot + 1) * per_expert])
                            .map(|(a, b)| a + b)
                            .collect();
                        assert_eq!(folded[range], want[..], "{stem} expert {expert}");
                        assert_ne!(want, plain[expert * per_expert..(expert + 1) * per_expert]);
                    }
                }
            }
        }
        // Other linears read as before.
        assert_eq!(
            checkpoint
                .dequantize_linear(0, "mlp.shared_expert.down_proj.weight", H, INTER)
                .unwrap(),
            checkpoint
                .linear(0, "mlp.shared_expert.down_proj.weight", H, INTER)
                .unwrap()
                .dequantize()
                .unwrap()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `expert-extra-planes` with `q8_0-linears`: the shared expert's down
    /// projection at Q8_0 beside routed stacks with extra planes. Each reads as
    /// it would alone.
    #[test]
    fn extra_planes_compose_with_q8_linears() {
        let dir = scratch("q8");
        let shared = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight";
        let codes: Vec<u8> = (0..H * INTER)
            .map(|i| ((i * 37 % 255) as u8).wrapping_sub(127))
            .collect();
        let q8_scales: Vec<f32> = (0..H * INTER / 32)
            .map(|i| 0.001 * (i % 7 + 1) as f32)
            .collect();
        write(&dir, |manifest, tensors| {
            manifest["extensions"] =
                json!([QWEN4_Q8_EXTENSION, QWEN4_EXPERT_EXTRA_PLANES_EXTENSION]);
            tensors.retain(|tensor| !tensor.0.starts_with(shared));
            tensors.push((
                format!("{shared}.q8_0"),
                "I8",
                vec![H, INTER],
                codes.clone(),
            ));
            tensors.push((
                format!("{shared}.q8_0_scales"),
                "F16",
                vec![H, INTER / 32],
                q8_scales
                    .iter()
                    .flat_map(|&s| half::f16::from_f32(s).to_bits().to_le_bytes())
                    .collect(),
            ));
        });
        let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
        assert!(checkpoint.is_q8(0, "mlp.shared_expert.down_proj.weight"));
        let dense = checkpoint
            .dequantize_linear(0, "mlp.shared_expert.down_proj.weight", H, INTER)
            .unwrap();
        for (index, (&got, &code)) in dense.iter().zip(&codes).enumerate().step_by(97) {
            let scale = half::f16::from_f32(q8_scales[index / 32]).to_f32();
            assert_eq!(
                got,
                f32::from(code.cast_signed()) * scale,
                "q8 value {index}"
            );
        }
        let extra = checkpoint.expert_extra_planes(0).unwrap().unwrap();
        assert_eq!(extra.slots.experts(), HOT);
        let base = checkpoint
            .ternary(0, "mlp.experts.down_proj", EXPERTS * H, INTER)
            .unwrap();
        assert_eq!(
            checkpoint
                .dequantize_linear(0, "mlp.experts.down_proj", EXPERTS * H, INTER)
                .unwrap(),
            extra
                .dequantize_stack(&base, extra.projection("mlp.experts.down_proj").unwrap())
                .unwrap()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn malformed_extra_planes_are_refused() {
        type Edit = fn(&mut Value, &mut Tensors);
        // Refused when the checkpoint opens.
        let at_open: [(&str, Edit); 5] = [
            ("unknown extension", |manifest, _| {
                manifest["extensions"] = json!(["expert-extra-planes-v2"]);
            }),
            ("spec without the extension", |manifest, _| {
                manifest["extensions"] = json!([]);
            }),
            ("four planes", |manifest, _| {
                manifest["expert_extra_planes"]["planes"] = json!(2);
            }),
            ("expert past the count", |manifest, _| {
                manifest["expert_extra_planes"]["experts_by_layer"] = json!([[1, 4]]);
            }),
            ("unsorted experts", |manifest, _| {
                manifest["expert_extra_planes"]["experts_by_layer"] = json!([[3, 1]]);
            }),
        ];
        for (index, (what, edit)) in at_open.into_iter().enumerate() {
            let dir = scratch(&format!("open-{index}"));
            write(&dir, edit);
            assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err(), "{what}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
        // Refused when the layer's extra planes are read (and so by the resident
        // load and `dequantize_linear`).
        let at_read: [(&str, Edit); 7] = [
            ("slot map disagrees with the manifest", |manifest, _| {
                manifest["expert_extra_planes"]["experts_by_layer"] = json!([[1, 2]]);
            }),
            ("slot map without manifest experts", |manifest, _| {
                manifest["expert_extra_planes"]["experts_by_layer"] = json!([[]]);
            }),
            (
                "manifest experts without stored extra planes",
                |_, tensors| {
                    tensors.retain(|tensor| !tensor.0.contains(".extra_plane"));
                },
            ),
            (
                "extra planes without a slot map or manifest experts",
                |manifest, tensors| {
                    manifest["expert_extra_planes"]["experts_by_layer"] = json!([[]]);
                    tensors.retain(|tensor| !tensor.0.ends_with("extra_plane_slots"));
                },
            ),
            ("extra planes without the extension", |manifest, tensors| {
                let fields = manifest.as_object_mut().unwrap();
                fields.remove("extensions");
                fields.remove("expert_extra_planes");
                tensors.retain(|tensor| !tensor.0.ends_with("extra_plane_slots"));
            }),
            ("extra planes of the wrong shape", |_, tensors| {
                for tensor in tensors.iter_mut() {
                    if tensor.0.ends_with("down_proj.extra_plane.scales") {
                        tensor.2 = vec![1, 1, H, INTER / 128];
                        tensor.3.truncate(H * INTER / 128 * 2);
                    }
                }
            }),
            ("a slot used twice", |_, tensors| {
                let last = tensors.last_mut().unwrap();
                last.3 = [-1i32, 0, -1, 0]
                    .iter()
                    .flat_map(|slot| slot.to_le_bytes())
                    .collect();
            }),
        ];
        for (index, (what, edit)) in at_read.into_iter().enumerate() {
            let dir = scratch(&format!("read-{index}"));
            write(&dir, edit);
            let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
            assert!(checkpoint.expert_extra_planes(0).is_err(), "{what}");
            assert!(
                checkpoint
                    .dequantize_linear(0, "mlp.experts.down_proj", EXPERTS * H, INTER)
                    .is_err(),
                "{what}"
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}
