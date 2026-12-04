//! DFlash block-diffusion drafter on the resident Qwen3.6 executor.
//!
//! The drafter (`z-lab/Qwen3.6-27B-DFlash`: five Qwen3 layers) conditions on the
//! target's residual stream after a few layers, projected once per consumed
//! position into each layer's key/value cache, and drafts a block of tokens in a
//! single non-autoregressive pass from `[anchor, mask, mask, ...]`. It shares the
//! target's token embedding and language head.
//!
//! Its numerics never reach the output: the target keeps a drafted token only if
//! it equals the target's own greedy choice. So the drafter runs on int8 weights
//! (one f32 scale per row), f16 tensor-core products and CUDA transcendentals,
//! which halves its bytes and lets it sit beside the target in VRAM.

use super::*;

/// The drafter's shape, from its `config.json`.
#[derive(Debug, Clone)]
pub struct DFlashConfig {
    /// Hidden width (the target's).
    pub hidden: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// MLP width.
    pub intermediate: usize,
    /// Target decoder layers whose residual stream conditions the drafter.
    pub target_layers: Vec<usize>,
    /// Tokens per drafted block, the anchor included.
    pub block_size: usize,
    /// The mask token filling the block after the anchor.
    pub mask_token: u32,
    /// RoPE base.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Window of the sliding (causal) layers.
    pub sliding_window: usize,
    /// Per layer: sliding-window attention (`true`, keys within
    /// `sliding_window` positions) or full attention (`false`).
    pub sliding: Vec<bool>,
    /// Per layer: whether a block row sees only the block rows up to its own
    /// (`true`) or the whole block (`false`). DFlash v1 makes exactly its sliding
    /// layers causal; DFlash2 sets `is_causal: false` for every layer.
    pub causal: Vec<bool>,
    /// DFlash2's additions (dynamic convolutions and the candidate selector), or
    /// `None` for a v1 drafter.
    pub v2: Option<DFlash2Config>,
    /// Weight precision on the device: 8 (one scale per row) or 4 (one f16 scale
    /// per 64 columns of a row). The drafter's numerics never reach the output.
    pub weight_bits: u8,
}

/// What `DFlash2DraftModel` adds to a v1 drafter (`dflash_config` keys).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2Config {
    /// Taps of each grouped dynamic causal convolution (`conv_kernel_size`).
    pub conv_kernel: usize,
    /// Channels sharing one dynamic tap (`conv_group_size`).
    pub conv_group: usize,
    /// Width of the candidate selector's codebooks (`selector_rank`).
    pub selector_rank: usize,
    /// Candidates per drafted position (`selector_top_k`, at most 32).
    pub selector_top_k: usize,
}

/// Head width the drafter kernels are written for.
const HEAD_DIM: usize = 128;

/// A drafter weight on the device.
enum W8 {
    /// int8 with one f32 scale per row.
    Int8 {
        weight: CudaSlice<i8>,
        scale: CudaSlice<f32>,
        rows: usize,
        columns: usize,
    },
    /// Offset-8 nibbles with one f16 scale per 64 columns, laid out for
    /// `dflash_w4_block*` (see `dflash.cu`).
    Int4 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u16>,
        rows: usize,
        columns: usize,
    },
}

impl W8 {
    const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Int8 { rows, columns, .. } | Self::Int4 { rows, columns, .. } => {
                (*rows, *columns)
            }
        }
    }
}

struct DraftLayer {
    input_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    q: W8,
    /// k | v.
    kv: W8,
    o: W8,
    /// gate | up.
    gate_up: W8,
    down: W8,
    /// `[capacity, kv_heads * 128]`.
    key_cache: CudaSlice<f32>,
    value_cache: CudaSlice<f32>,
    sliding: bool,
    causal: bool,
    /// DFlash2: the convolutions around the attention and MLP branches.
    attention_conv: Option<DynamicConv>,
    mlp_conv: Option<DynamicConv>,
}

/// One `GroupedDynamicCausalConv`: `prepare` convolves the branch input with
/// `base[0]` plus the first half of the dynamic taps, `finish` the branch output
/// with `base[1]` plus the second half (both halves projected from the input).
struct DynamicConv {
    /// `kernel_projection`, `[2 * kernel * groups, hidden]`.
    projection: W8,
    /// `base_kernel`, `[2, kernel, hidden]`.
    base: CudaSlice<f32>,
}

/// DFlash2's candidate selector and the scratch of its additions.
struct Selector {
    params: DFlash2Config,
    /// `hidden_projection`, `[rank, hidden]`.
    hidden_projection: W8,
    /// bf16 `[codebook_rows, rank]` predecessor and successor codebooks.
    predecessor: CudaSlice<u16>,
    successor: CudaSlice<u16>,
    codebook_rows: usize,
    /// `[block, rank]` projected final hidden states.
    projected: CudaSlice<f32>,
    /// `[block, 2 * kernel * groups]` dynamic taps of the current convolution.
    dynamic: CudaSlice<f32>,
    /// `[block, hidden]` convolution output.
    conv: CudaSlice<f32>,
    /// `[block, TOPK_CHUNKS, k]` per-chunk candidates, then `[block, k]` merged.
    chunk_value: CudaSlice<f32>,
    chunk_index: CudaSlice<u32>,
    top_value: CudaSlice<f32>,
    top_index: CudaSlice<u32>,
}

/// Vocabulary chunks of the first top-k stage, per drafted row.
const TOPK_CHUNKS: usize = 64;

struct Functions {
    split_act: CudaFunction,
    rows16: CudaFunction,
    rows64: CudaFunction,
    w4_block16: CudaFunction,
    w4_block64: CudaFunction,
    reduce: CudaFunction,
    concat: CudaFunction,
    norm_rope: CudaFunction,
    attention: CudaFunction,
    swiglu: CudaFunction,
    grouped_conv: CudaFunction,
    topk: CudaFunction,
    select_path: CudaFunction,
}

impl Functions {
    fn load(module: &Arc<CudaModule>) -> Result<Self, BackendError> {
        let function = |name: &str| {
            module
                .load_function(name)
                .map_err(|error| driver_err("resolve drafter kernel", &error))
        };
        Ok(Self {
            split_act: function("dflash_split_act")?,
            rows16: function("dflash_w8_rows16")?,
            rows64: function("dflash_w8_rows64")?,
            w4_block16: function("dflash_w4_block16")?,
            w4_block64: function("dflash_w4_block64")?,
            reduce: function("dflash_reduce")?,
            concat: function("dflash_concat_features")?,
            norm_rope: function("dflash_norm_rope")?,
            attention: function("dflash_attention")?,
            swiglu: function("dflash_swiglu_fused")?,
            grouped_conv: function("dflash_grouped_conv")?,
            topk: function("dflash_topk")?,
            select_path: function("dflash_select_path")?,
        })
    }
}

/// Activation staging and K-split partials for the drafter's GEMMs.
struct GemmScratch {
    /// f16 activation staging, `[64, max k]`.
    act16: CudaSlice<u16>,
    /// `[splits, m, n]` partials for the widest split launch.
    partial: CudaSlice<f32>,
    /// `dflash_w4_block*` blocks resident at once on this device.
    resident: u32,
}

/// K-splits for a 4-bit drafter GEMM of `rows x columns`: the fewest that
/// minimizes waves x 256-column chunks per block (see `salt_v2_mma_splits`).
fn gemm_splits(rows: usize, columns: usize, resident: u32) -> u32 {
    let blocks = rows.div_ceil(128).max(1) as u32;
    let chunks = (columns / 256).max(1) as u32;
    (1..=8u32.min(chunks))
        .min_by_key(|&splits| {
            (
                (blocks * splits).div_ceil(resident.max(1)) * chunks.div_ceil(splits),
                splits,
            )
        })
        .unwrap_or(1)
}

/// The target's embedding gather: `selected` token rows into `[selected, hidden]`,
/// already in the model's basis.
pub(super) type EmbeddingGather<'a> =
    dyn FnMut(&CudaSlice<u32>, &mut CudaSlice<f32>, u32) -> Result<(), BackendError> + 'a;

/// The drafter's weights, caches and scratch.
pub(super) struct Drafter {
    config: DFlashConfig,
    functions: Functions,
    fc: W8,
    hidden_norm: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    layers: Vec<DraftLayer>,
    inv_freq: CudaSlice<f32>,
    /// f16 activation staging, `[64, max k]`.
    gemm: GemmScratch,
    /// `[64, layers * hidden]` concatenated target features.
    concat: CudaSlice<f32>,
    /// `[64, hidden]` projected and normalized context.
    ctx_hidden: CudaSlice<f32>,
    ctx_norm: CudaSlice<f32>,
    /// `[64, 2 * kv width]`.
    kv: CudaSlice<f32>,
    /// `[block, hidden]` block residual, normalized input and branch.
    h: CudaSlice<f32>,
    hn: CudaSlice<f32>,
    branch: CudaSlice<f32>,
    /// `[block, heads * 128]`.
    q: CudaSlice<f32>,
    q_rot: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    /// `[block, 2 * intermediate]` and `[block, intermediate]`.
    gate_up: CudaSlice<f32>,
    act: CudaSlice<f32>,
    /// `[block]` block token ids.
    tokens: CudaSlice<u32>,
    /// DFlash2's selector and scratch, or `None` for a v1 drafter.
    selector: Option<Selector>,
    /// Positions whose target features are in the caches.
    pub(super) context: usize,
    capacity: usize,
}

impl std::fmt::Debug for Drafter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Drafter")
            .field("config", &self.config)
            .field("context", &self.context)
            .finish_non_exhaustive()
    }
}

fn quantize(
    stream: &Arc<CudaStream>,
    values: &[f32],
    rows: usize,
    columns: usize,
    name: &str,
    bits: u8,
) -> Result<W8, BackendError> {
    if values.len() != rows * columns || !rows.is_multiple_of(16) || !columns.is_multiple_of(64) {
        return Err(invalid(format!(
            "drafter tensor {name} is {} values for [{rows}, {columns}] (rows must be a \
             multiple of 16, columns of 64)",
            values.len()
        )));
    }
    if bits == 4 {
        return quantize4(stream, values, rows, columns);
    }
    let mut weight = vec![0i8; values.len()];
    let mut scale = vec![0f32; rows];
    for (row, (out, values)) in weight
        .chunks_mut(columns)
        .zip(values.chunks(columns))
        .enumerate()
    {
        let peak = values
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        let step = if peak > 0.0 { peak / 127.0 } else { 1.0 };
        scale[row] = step;
        for (slot, value) in out.iter_mut().zip(values) {
            *slot = (value / step).round().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok(W8::Int8 {
        weight: stream
            .clone_htod(&weight)
            .map_err(|error| driver_err("upload drafter weight", &error))?,
        scale: stream
            .clone_htod(&scale)
            .map_err(|error| driver_err("upload drafter scale", &error))?,
        rows,
        columns,
    })
}

/// 4-bit quantization: per row and 64-column chunk, `scale = max|w| / 7` and
/// nibble `round(w / scale) + 8` clamped to 1..=15, packed so quad thread c's
/// sixteen columns of a chunk are two words with each column pair at
/// `(word >> 4k) & 0x000F000F`.
fn quantize4(
    stream: &Arc<CudaStream>,
    values: &[f32],
    rows: usize,
    columns: usize,
) -> Result<W8, BackendError> {
    let chunks = columns / 64;
    let mut weight = vec![0u8; rows * columns / 2];
    let mut scale = vec![0u16; rows * chunks];
    for row in 0..rows {
        for chunk in 0..chunks {
            let source = &values[row * columns + chunk * 64..row * columns + chunk * 64 + 64];
            let peak = source
                .iter()
                .fold(0.0f32, |peak, value| peak.max(value.abs()));
            let step = half::f16::from_f32(if peak > 0.0 { peak / 7.0 } else { 1.0 });
            scale[row * chunks + chunk] = step.to_bits();
            let step = step.to_f32();
            let nibble = |value: f32| ((value / step).round().clamp(-7.0, 7.0) as i32 + 8) as u32;
            for quad in 0..4 {
                for word in 0..2 {
                    let mut packed = 0u32;
                    for j in 0..8 {
                        let column = 16 * quad + 8 * word + j;
                        let shift = if j % 2 == 0 {
                            4 * (j / 2)
                        } else {
                            16 + 4 * (j / 2)
                        };
                        packed |= nibble(source[column]) << shift;
                    }
                    let at = row * columns / 2 + chunk * 32 + quad * 8 + word * 4;
                    weight[at..at + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
        }
    }
    Ok(W8::Int4 {
        weight: stream
            .clone_htod(&weight)
            .map_err(|error| driver_err("upload drafter weight", &error))?,
        scale: stream
            .clone_htod(&scale)
            .map_err(|error| driver_err("upload drafter scale", &error))?,
        rows,
        columns,
    })
}

/// Fetch one drafter tensor as f32 with its shape.
pub type DFlashFetch<'a> = dyn FnMut(&str) -> Result<(Vec<f32>, Vec<usize>), BackendError> + 'a;

impl Drafter {
    pub(super) fn build(
        stream: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        config: DFlashConfig,
        capacity: usize,
        fetch: &mut DFlashFetch<'_>,
    ) -> Result<Self, BackendError> {
        let hidden = config.hidden;
        let kv_width = config.kv_heads * HEAD_DIM;
        let q_width = config.heads * HEAD_DIM;
        let block = config.block_size;
        if config.sliding.is_empty() || block == 0 || block > QWEN35_VERIFY_MAX {
            return Err(invalid(
                "drafter config: no layers, or a block above the verify limit",
            ));
        }
        let bits = config.weight_bits;
        if bits != 4 && bits != 8 {
            return Err(invalid("drafter weight bits must be 4 or 8"));
        }
        let functions = Functions::load(module)?;
        if config.causal.len() != config.sliding.len() {
            return Err(invalid(
                "drafter config: causal flags differ from its layers",
            ));
        }
        if let Some(params) = config.v2
            && (params.conv_kernel == 0
                || params.conv_group == 0
                || !hidden.is_multiple_of(params.conv_group)
                || params.selector_top_k == 0
                || params.selector_top_k > 32
                || params.selector_rank == 0)
        {
            return Err(invalid(format!(
                "unsupported DFlash2 parameters {params:?}"
            )));
        }
        let mut matrix = |name: &str, rows: usize, columns: usize| {
            let (values, shape) = fetch(name)?;
            if shape != [rows, columns] {
                return Err(invalid(format!(
                    "drafter tensor {name} has shape {shape:?}"
                )));
            }
            quantize(stream, &values, rows, columns, name, bits)
        };
        let fc = matrix("fc.weight", hidden, config.target_layers.len() * hidden)?;
        let mut vector = |name: &str, len: usize| {
            let (values, shape) = fetch(name)?;
            if shape != [len] {
                return Err(invalid(format!(
                    "drafter tensor {name} has shape {shape:?}"
                )));
            }
            stream
                .clone_htod(&values)
                .map_err(|error| driver_err("upload drafter vector", &error))
        };
        let hidden_norm = vector("hidden_norm.weight", hidden)?;
        let norm = vector("norm.weight", hidden)?;
        let zeros = |len: usize, what: &str| {
            stream
                .alloc_zeros::<f32>(len)
                .map_err(|error| alloc_or_backend(what, &error, len * 4))
        };
        let mut layers = Vec::with_capacity(config.sliding.len());
        for (index, &sliding) in config.sliding.iter().enumerate() {
            let name = |suffix: &str| format!("layers.{index}.{suffix}");
            let fuse =
                |fetch: &mut DFlashFetch<'_>, a: &str, b: &str, rows: usize, columns: usize| {
                    let (mut first, shape) = fetch(a)?;
                    if shape != [rows, columns] {
                        return Err(invalid(format!("drafter tensor {a} has shape {shape:?}")));
                    }
                    let (second, shape) = fetch(b)?;
                    if shape != [rows, columns] {
                        return Err(invalid(format!("drafter tensor {b} has shape {shape:?}")));
                    }
                    first.extend_from_slice(&second);
                    quantize(stream, &first, 2 * rows, columns, a, bits)
                };
            let kv = fuse(
                fetch,
                &name("self_attn.k_proj.weight"),
                &name("self_attn.v_proj.weight"),
                kv_width,
                hidden,
            )?;
            let gate_up = fuse(
                fetch,
                &name("mlp.gate_proj.weight"),
                &name("mlp.up_proj.weight"),
                config.intermediate,
                hidden,
            )?;
            let (values, _) = fetch(&name("self_attn.q_proj.weight"))?;
            let q = quantize(stream, &values, q_width, hidden, "q_proj", bits)?;
            let (values, _) = fetch(&name("self_attn.o_proj.weight"))?;
            let o = quantize(stream, &values, hidden, q_width, "o_proj", bits)?;
            let (values, _) = fetch(&name("mlp.down_proj.weight"))?;
            let down = quantize(
                stream,
                &values,
                hidden,
                config.intermediate,
                "down_proj",
                bits,
            )?;
            let conv = |fetch: &mut DFlashFetch<'_>, prefix: &str| {
                let Some(params) = config.v2 else {
                    return Ok(None);
                };
                let taps = 2 * params.conv_kernel * (hidden / params.conv_group);
                let projection_name = name(&format!("{prefix}.kernel_projection.weight"));
                let (values, shape) = fetch(&projection_name)?;
                if shape != [taps, hidden] {
                    return Err(invalid(format!(
                        "drafter tensor {projection_name} has shape {shape:?}"
                    )));
                }
                let projection = quantize(stream, &values, taps, hidden, &projection_name, bits)?;
                let base_name = name(&format!("{prefix}.base_kernel"));
                let (values, shape) = fetch(&base_name)?;
                if shape != [2, params.conv_kernel, hidden] {
                    return Err(invalid(format!(
                        "drafter tensor {base_name} has shape {shape:?}"
                    )));
                }
                let base = stream
                    .clone_htod(&values)
                    .map_err(|error| driver_err("upload drafter conv kernel", &error))?;
                Ok(Some(DynamicConv { projection, base }))
            };
            let attention_conv = conv(fetch, "attention_conv")?;
            let mlp_conv = conv(fetch, "mlp_conv")?;
            let mut vector = |suffix: &str, len: usize| {
                let (values, shape) = fetch(&name(suffix))?;
                if shape != [len] {
                    return Err(invalid(format!(
                        "drafter tensor {suffix} has shape {shape:?}"
                    )));
                }
                stream
                    .clone_htod(&values)
                    .map_err(|error| driver_err("upload drafter vector", &error))
            };
            layers.push(DraftLayer {
                attention_conv,
                mlp_conv,
                causal: config.causal[index],
                input_norm: vector("input_layernorm.weight", hidden)?,
                post_norm: vector("post_attention_layernorm.weight", hidden)?,
                q_norm: vector("self_attn.q_norm.weight", HEAD_DIM)?,
                k_norm: vector("self_attn.k_norm.weight", HEAD_DIM)?,
                q,
                kv,
                o,
                gate_up,
                down,
                key_cache: zeros(capacity * kv_width, "allocate drafter key cache")?,
                value_cache: zeros(capacity * kv_width, "allocate drafter value cache")?,
                sliding,
            });
        }
        let inv_freq: Vec<f32> = (0..HEAD_DIM / 2)
            .map(|lane| 1.0 / config.rope_theta.powf((2 * lane) as f32 / HEAD_DIM as f32))
            .collect();
        let features = config.target_layers.len() * hidden;
        let max_k = features.max(config.intermediate).max(q_width).max(hidden);
        let rows = PREFILL_CHUNK;
        let selector = match config.v2 {
            None => None,
            Some(params) => {
                let rank = params.selector_rank;
                let k = params.selector_top_k;
                let (values, shape) = fetch("candidate_selector.hidden_projection.weight")?;
                if shape != [rank, hidden] {
                    return Err(invalid(format!(
                        "drafter selector hidden_projection has shape {shape:?}"
                    )));
                }
                let hidden_projection =
                    quantize(stream, &values, rank, hidden, "hidden_projection", bits)?;
                let mut codebook = |name: &str| {
                    let (values, shape) = fetch(name)?;
                    if shape.len() != 2 || shape[1] != rank {
                        return Err(invalid(format!(
                            "drafter tensor {name} has shape {shape:?}"
                        )));
                    }
                    let bits: Vec<u16> = values
                        .iter()
                        .map(|&value| half::bf16::from_f32(value).to_bits())
                        .collect();
                    let device = stream
                        .clone_htod(&bits)
                        .map_err(|error| driver_err("upload drafter codebook", &error))?;
                    Ok((device, shape[0]))
                };
                let (predecessor, rows_a) = codebook("candidate_selector.predecessor_codebook")?;
                let (successor, rows_b) = codebook("candidate_selector.successor_codebook")?;
                if rows_a != rows_b {
                    return Err(invalid("drafter codebooks differ in vocabulary"));
                }
                let taps = 2 * params.conv_kernel * (hidden / params.conv_group);
                Some(Selector {
                    params,
                    hidden_projection,
                    predecessor,
                    successor,
                    codebook_rows: rows_a,
                    projected: zeros(block * rank, "allocate drafter selector")?,
                    dynamic: zeros(block * taps, "allocate drafter conv taps")?,
                    conv: zeros(block * hidden, "allocate drafter conv")?,
                    chunk_value: zeros(block * TOPK_CHUNKS * k, "allocate drafter top-k")?,
                    chunk_index: stream.alloc_zeros::<u32>(block * TOPK_CHUNKS * k).map_err(
                        |error| {
                            alloc_or_backend("allocate drafter top-k", &error, block * 64 * k * 4)
                        },
                    )?,
                    top_value: zeros(block * k, "allocate drafter top-k")?,
                    top_index: stream.alloc_zeros::<u32>(block * k).map_err(|error| {
                        alloc_or_backend("allocate drafter top-k", &error, block * k * 4)
                    })?,
                })
            }
        };
        Ok(Self {
            selector,
            fc,
            hidden_norm,
            norm,
            layers,
            inv_freq: stream
                .clone_htod(&inv_freq)
                .map_err(|error| driver_err("upload drafter RoPE", &error))?,
            gemm: {
                let sms = stream
                    .context()
                    .attribute(
                        sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    )
                    .map_err(|error| driver_err("query SM count", &error))?;
                let resident = 4 * u32::try_from(sms.max(1)).unwrap_or(1);
                let kv2 = 2 * kv_width;
                // (rows, columns, activation rows) of every drafter GEMM.
                let (taps, rank) = config.v2.map_or((16, 16), |params| {
                    (
                        2 * params.conv_kernel * (hidden / params.conv_group),
                        params.selector_rank,
                    )
                });
                let shapes = [
                    (taps, hidden, block),
                    (rank, hidden, block),
                    (q_width, hidden, block),
                    (kv2, hidden, block),
                    (hidden, q_width, block),
                    (2 * config.intermediate, hidden, block),
                    (hidden, config.intermediate, block),
                    (hidden, features, rows),
                    (kv2, hidden, rows),
                ];
                let partial = shapes
                    .iter()
                    .map(|&(n, k, m)| {
                        let splits = gemm_splits(n, k, resident) as usize;
                        if splits > 1 { splits * m * n } else { 0 }
                    })
                    .max()
                    .unwrap_or(0)
                    .max(1);
                GemmScratch {
                    act16: stream.alloc_zeros::<u16>(rows * max_k).map_err(|error| {
                        alloc_or_backend("allocate drafter staging", &error, rows * max_k * 2)
                    })?,
                    partial: zeros(partial, "allocate drafter partials")?,
                    resident,
                }
            },
            concat: zeros(rows * features, "allocate drafter features")?,
            ctx_hidden: zeros(rows * hidden, "allocate drafter context")?,
            ctx_norm: zeros(rows * hidden, "allocate drafter context")?,
            kv: zeros(rows * 2 * kv_width, "allocate drafter kv")?,
            h: zeros(block * hidden, "allocate drafter block")?,
            hn: zeros(block * hidden, "allocate drafter block")?,
            branch: zeros(block * hidden, "allocate drafter block")?,
            q: zeros(block * q_width, "allocate drafter query")?,
            q_rot: zeros(block * q_width, "allocate drafter query")?,
            attn: zeros(block * q_width, "allocate drafter attention")?,
            gate_up: zeros(block * 2 * config.intermediate, "allocate drafter mlp")?,
            act: zeros(block * config.intermediate, "allocate drafter mlp")?,
            tokens: stream
                .alloc_zeros::<u32>(block)
                .map_err(|error| alloc_or_backend("allocate drafter tokens", &error, block * 4))?,
            context: 0,
            capacity,
            functions,
            config,
        })
    }

    /// `out[r * out_stride + row] = input[r] . weight[row]` for `m` rows of `input`.
    fn w8(
        functions: &Functions,
        stream: &CudaStream,
        gemm: &mut GemmScratch,
        weight: &W8,
        input: &CudaSlice<f32>,
        m: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        let (rows, columns) = weight.shape();
        let k = to_u32(columns, "drafter columns")?;
        let n = to_u32(rows, "drafter rows")?;
        let m_u32 = to_u32(m, "drafter rows")?;
        let padded = m_u32.div_ceil(8) * 8;
        let mut builder = stream.launch_builder(&functions.split_act);
        builder.arg(input).arg(&mut gemm.act16).arg(&m_u32).arg(&k);
        run(
            &mut builder,
            LaunchConfig {
                grid_dim: (padded, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            "launch dflash_split_act",
        )?;
        let cfg = LaunchConfig {
            grid_dim: (n / 16, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        match weight {
            W8::Int8 { weight, scale, .. } => {
                let function = if m <= 16 {
                    &functions.rows16
                } else {
                    &functions.rows64
                };
                let mut builder = stream.launch_builder(function);
                builder
                    .arg(weight)
                    .arg(scale)
                    .arg(&gemm.act16)
                    .arg(out)
                    .arg(&n)
                    .arg(&k)
                    .arg(&m_u32)
                    .arg(&n);
                run(&mut builder, cfg, "launch dflash W8 GEMM")
            }
            W8::Int4 { weight, scale, .. } => {
                let function = if m <= 16 {
                    &functions.w4_block16
                } else {
                    &functions.w4_block64
                };
                let splits = gemm_splits(rows, columns, gemm.resident);
                if splits > 1 && splits as usize * m * rows > gemm.partial.len() {
                    return Err(invalid(format!(
                        "drafter GEMM {rows}x{columns} over {m} rows exceeds its split scratch"
                    )));
                }
                let mut builder = stream.launch_builder(function);
                builder
                    .arg(weight)
                    .arg(scale)
                    .arg(&gemm.act16)
                    .arg(&mut *out)
                    .arg(&mut gemm.partial)
                    .arg(&n)
                    .arg(&k)
                    .arg(&m_u32)
                    .arg(&n);
                run(
                    &mut builder,
                    LaunchConfig {
                        grid_dim: (n.div_ceil(128), splits, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    "launch dflash W4 GEMM",
                )?;
                if splits > 1 {
                    let mut builder = stream.launch_builder(&functions.reduce);
                    builder
                        .arg(&gemm.partial)
                        .arg(out)
                        .arg(&n)
                        .arg(&m_u32)
                        .arg(&splits)
                        .arg(&n);
                    run(&mut builder, elementwise(m * rows), "launch dflash reduce")?;
                }
                Ok(())
            }
        }
    }

    /// Project `rows` positions' captured target features (`features`,
    /// `[layers, PREFILL_CHUNK, hidden]`) into every layer's key/value cache at
    /// positions `self.context ..`.
    pub(super) fn ingest(
        &mut self,
        stream: &Arc<CudaStream>,
        add_rmsnorm_fn: &CudaFunction,
        features: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 {
            return Ok(());
        }
        if rows > PREFILL_CHUNK || self.context + rows > self.capacity {
            return Err(invalid("drafter context is full"));
        }
        let hidden = self.config.hidden;
        let layers_n = self.config.target_layers.len();
        let kv_width = self.config.kv_heads * HEAD_DIM;
        let total = to_u32(layers_n * rows * hidden, "drafter features")?;
        let (layers_u32, rows_u32, hidden_u32, stride) = (
            to_u32(layers_n, "layers")?,
            to_u32(rows, "rows")?,
            to_u32(hidden, "hidden")?,
            to_u32(PREFILL_CHUNK, "chunk")?,
        );
        let mut builder = stream.launch_builder(&self.functions.concat);
        builder
            .arg(features)
            .arg(&mut self.concat)
            .arg(&layers_u32)
            .arg(&rows_u32)
            .arg(&hidden_u32)
            .arg(&stride);
        run(
            &mut builder,
            elementwise(total as usize),
            "launch dflash_concat_features",
        )?;
        Self::w8(
            &self.functions,
            stream,
            &mut self.gemm,
            &self.fc,
            &self.concat,
            rows,
            &mut self.ctx_hidden,
        )?;
        plain_rmsnorm(
            stream,
            add_rmsnorm_fn,
            &mut self.ctx_hidden,
            &self.branch,
            &self.hidden_norm,
            &mut self.ctx_norm,
            hidden,
            self.config.rms_eps,
            false,
            rows,
        )?;
        let position0 = to_i32(self.context, "drafter position")?;
        let kv_stride = to_u32(2 * kv_width, "kv width")?;
        let out_stride = to_u32(kv_width, "kv width")?;
        let value_offset = out_stride;
        let zero = 0u32;
        for layer in &mut self.layers {
            Self::w8(
                &self.functions,
                stream,
                &mut self.gemm,
                &layer.kv,
                &self.ctx_norm,
                rows,
                &mut self.kv,
            )?;
            let start = self.context * kv_width;
            let mut keys = layer.key_cache.slice_mut(start..start + rows * kv_width);
            let mut values = layer.value_cache.slice_mut(start..start + rows * kv_width);
            let mut builder = stream.launch_builder(&self.functions.norm_rope);
            builder
                .arg(&self.kv)
                .arg(&kv_stride)
                .arg(&zero)
                .arg(&layer.k_norm)
                .arg(&self.inv_freq)
                .arg(&mut keys)
                .arg(&out_stride)
                .arg(&position0)
                .arg(&self.config.rms_eps)
                .arg(&mut values)
                .arg(&value_offset);
            run(
                &mut builder,
                LaunchConfig {
                    grid_dim: (to_u32(self.config.kv_heads, "kv heads")?, rows_u32, 1),
                    block_dim: (HEAD_DIM as u32, 1, 1),
                    shared_mem_bytes: 0,
                },
                "launch dflash_norm_rope (context)",
            )?;
        }
        self.context += rows;
        Ok(())
    }

    /// Run the drafter over `[anchor, mask, ...]` at `position` (the anchor's
    /// position, which must be the context length), leaving the final normalized
    /// block hidden states in [`Self::hidden`].
    pub(super) fn draft_hidden(
        &mut self,
        stream: &Arc<CudaStream>,
        add_rmsnorm_fn: &CudaFunction,
        gather: &mut EmbeddingGather<'_>,
        anchor: u32,
        position: usize,
    ) -> Result<(), BackendError> {
        if position != self.context {
            return Err(invalid(format!(
                "drafter context holds {} positions, asked to draft at {position}",
                self.context
            )));
        }
        let block = self.config.block_size;
        if position + block > self.capacity {
            return Err(invalid("drafter context is full"));
        }
        let hidden = self.config.hidden;
        let q_width = self.config.heads * HEAD_DIM;
        let kv_width = self.config.kv_heads * HEAD_DIM;
        let eps = self.config.rms_eps;
        let mut ids = vec![self.config.mask_token; block];
        ids[0] = anchor;
        stream
            .memcpy_htod(&ids, &mut self.tokens)
            .map_err(|error| driver_err("upload drafter block", &error))?;
        let block_u32 = to_u32(block, "block")?;
        // The target's own embedding gather, in the model's basis.
        gather(&self.tokens, &mut self.h, block_u32)?;

        let position0 = to_i32(position, "drafter position")?;
        let q_stride = to_u32(q_width, "q width")?;
        let kv_stride = to_u32(2 * kv_width, "kv width")?;
        let kv_out = to_u32(kv_width, "kv width")?;
        let zero = 0u32;
        let null = 0u64;
        let heads = to_i32(self.config.heads, "heads")?;
        let kv_heads = to_i32(self.config.kv_heads, "kv heads")?;
        let block_i32 = to_i32(block, "block")?;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let window = to_i32(self.config.sliding_window, "window")?;
        let span_bytes = to_u32((position + block) * 4, "drafter attention scores")?;
        if span_bytes > 48 * 1024 {
            return Err(invalid(
                "drafter context exceeds the attention kernel's shared memory",
            ));
        }
        let intermediate = to_u32(self.config.intermediate, "intermediate")?;
        let hidden_u32 = to_u32(hidden, "hidden")?;
        for index in 0..self.layers.len() {
            let layer = &mut self.layers[index];
            // DFlash2 leaves the previous layer's MLP branch in the selector's
            // convolution output.
            let previous = match &self.selector {
                Some(selector) => &selector.conv,
                None => &self.branch,
            };
            plain_rmsnorm(
                stream,
                add_rmsnorm_fn,
                &mut self.h,
                previous,
                &layer.input_norm,
                &mut self.hn,
                hidden,
                eps,
                index != 0,
                block,
            )?;
            // DFlash2: the attention reads the convolved normalized input.
            if let (Some(selector), Some(conv)) = (self.selector.as_mut(), &layer.attention_conv) {
                conv_prepare(
                    &self.functions,
                    stream,
                    &mut self.gemm,
                    selector,
                    conv,
                    &self.hn,
                    block,
                    hidden_u32,
                )?;
            }
            let attention_input = match (&self.selector, &layer.attention_conv) {
                (Some(selector), Some(_)) => &selector.conv,
                _ => &self.hn,
            };
            Self::w8(
                &self.functions,
                stream,
                &mut self.gemm,
                &layer.q,
                attention_input,
                block,
                &mut self.q,
            )?;
            let mut builder = stream.launch_builder(&self.functions.norm_rope);
            builder
                .arg(&self.q)
                .arg(&q_stride)
                .arg(&zero)
                .arg(&layer.q_norm)
                .arg(&self.inv_freq)
                .arg(&mut self.q_rot)
                .arg(&q_stride)
                .arg(&position0)
                .arg(&eps)
                .arg(&null)
                .arg(&zero);
            run(
                &mut builder,
                LaunchConfig {
                    grid_dim: (to_u32(self.config.heads, "heads")?, block_u32, 1),
                    block_dim: (HEAD_DIM as u32, 1, 1),
                    shared_mem_bytes: 0,
                },
                "launch dflash_norm_rope (query)",
            )?;
            Self::w8(
                &self.functions,
                stream,
                &mut self.gemm,
                &layer.kv,
                attention_input,
                block,
                &mut self.kv,
            )?;
            let start = position * kv_width;
            let mut keys = layer.key_cache.slice_mut(start..start + block * kv_width);
            let mut values = layer.value_cache.slice_mut(start..start + block * kv_width);
            let mut builder = stream.launch_builder(&self.functions.norm_rope);
            builder
                .arg(&self.kv)
                .arg(&kv_stride)
                .arg(&zero)
                .arg(&layer.k_norm)
                .arg(&self.inv_freq)
                .arg(&mut keys)
                .arg(&kv_out)
                .arg(&position0)
                .arg(&eps)
                .arg(&mut values)
                .arg(&kv_out);
            run(
                &mut builder,
                LaunchConfig {
                    grid_dim: (to_u32(self.config.kv_heads, "kv heads")?, block_u32, 1),
                    block_dim: (HEAD_DIM as u32, 1, 1),
                    shared_mem_bytes: 0,
                },
                "launch dflash_norm_rope (block keys)",
            )?;
            let causal = i32::from(layer.causal);
            let layer_window = if layer.sliding { window } else { 0 };
            let mut builder = stream.launch_builder(&self.functions.attention);
            builder
                .arg(&self.q_rot)
                .arg(&layer.key_cache)
                .arg(&layer.value_cache)
                .arg(&mut self.attn)
                .arg(&position0)
                .arg(&block_i32)
                .arg(&causal)
                .arg(&layer_window)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&scale);
            run(
                &mut builder,
                LaunchConfig {
                    grid_dim: (to_u32(self.config.heads, "heads")?, block_u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: span_bytes,
                },
                "launch dflash_attention",
            )?;
            Self::w8(
                &self.functions,
                stream,
                &mut self.gemm,
                &layer.o,
                &self.attn,
                block,
                &mut self.branch,
            )?;
            if let (Some(selector), Some(conv)) = (self.selector.as_mut(), &layer.attention_conv) {
                conv_finish(
                    &self.functions,
                    stream,
                    selector,
                    conv,
                    &self.branch,
                    block,
                    hidden_u32,
                )?;
            }
            let attention_branch = match (&self.selector, &layer.attention_conv) {
                (Some(selector), Some(_)) => &selector.conv,
                _ => &self.branch,
            };
            plain_rmsnorm(
                stream,
                add_rmsnorm_fn,
                &mut self.h,
                attention_branch,
                &layer.post_norm,
                &mut self.hn,
                hidden,
                eps,
                true,
                block,
            )?;
            if let (Some(selector), Some(conv)) = (self.selector.as_mut(), &layer.mlp_conv) {
                conv_prepare(
                    &self.functions,
                    stream,
                    &mut self.gemm,
                    selector,
                    conv,
                    &self.hn,
                    block,
                    hidden_u32,
                )?;
            }
            let mlp_input = match (&self.selector, &layer.mlp_conv) {
                (Some(selector), Some(_)) => &selector.conv,
                _ => &self.hn,
            };
            Self::w8(
                &self.functions,
                stream,
                &mut self.gemm,
                &layer.gate_up,
                mlp_input,
                block,
                &mut self.gate_up,
            )?;
            let mut builder = stream.launch_builder(&self.functions.swiglu);
            builder
                .arg(&self.gate_up)
                .arg(&mut self.act)
                .arg(&intermediate)
                .arg(&block_u32);
            run(
                &mut builder,
                elementwise(self.config.intermediate * block),
                "launch dflash_swiglu_fused",
            )?;
            Self::w8(
                &self.functions,
                stream,
                &mut self.gemm,
                &layer.down,
                &self.act,
                block,
                &mut self.branch,
            )?;
            if let (Some(selector), Some(conv)) = (self.selector.as_mut(), &layer.mlp_conv) {
                conv_finish(
                    &self.functions,
                    stream,
                    selector,
                    conv,
                    &self.branch,
                    block,
                    hidden_u32,
                )?;
            }
        }
        let last = match &self.selector {
            Some(selector) => &selector.conv,
            None => &self.branch,
        };
        plain_rmsnorm(
            stream,
            add_rmsnorm_fn,
            &mut self.h,
            last,
            &self.norm,
            &mut self.hn,
            hidden,
            eps,
            true,
            block,
        )?;
        // DFlash2: the selector's projection of every block row's final state.
        if let Some(selector) = self.selector.as_mut() {
            Self::w8(
                &self.functions,
                stream,
                &mut self.gemm,
                &selector.hidden_projection,
                &self.hn,
                block,
                &mut selector.projected,
            )?;
        }
        Ok(())
    }

    /// DFlash2: pick the drafted tokens after `anchor` from the target head's
    /// logits of block rows `1..block` (`logits`, `[rows, vocab]` from row 1):
    /// the top-k candidates per row, then the selector's greedy path, into
    /// `tokens` (`block - 1` entries).
    pub(super) fn select(
        &mut self,
        stream: &Arc<CudaStream>,
        logits: &CudaView<'_, f32>,
        vocab: usize,
        anchor: u32,
        tokens: &mut cudarc::driver::CudaViewMut<'_, u32>,
    ) -> Result<(), BackendError> {
        let selector = self
            .selector
            .as_mut()
            .ok_or_else(|| invalid("a DFlash v1 drafter has no candidate selector"))?;
        if vocab > selector.codebook_rows {
            return Err(invalid(format!(
                "target vocabulary {vocab} exceeds the drafter codebooks' {}",
                selector.codebook_rows
            )));
        }
        let rows = self.config.block_size - 1;
        let rank = selector.params.selector_rank;
        select_candidates(
            &self.functions,
            stream,
            &mut CandidateScratch {
                chunk_value: &mut selector.chunk_value,
                chunk_index: &mut selector.chunk_index,
                top_value: &mut selector.top_value,
                top_index: &mut selector.top_index,
            },
            &SelectorWeights {
                predecessor: &selector.predecessor,
                successor: &selector.successor,
                rank,
                top_k: selector.params.selector_top_k,
            },
            logits,
            vocab,
            rows,
            anchor,
            &selector.projected.slice(rank..),
            tokens,
        )
    }

    /// Whether this is a DFlash2 drafter (its tokens come from [`Self::select`]).
    pub(super) const fn has_selector(&self) -> bool {
        self.selector.is_some()
    }

    /// The last draft's final normalized hidden states, `[block, hidden]`.
    pub(super) const fn hidden(&self) -> &CudaSlice<f32> {
        &self.hn
    }

    pub(super) const fn block_size(&self) -> usize {
        self.config.block_size
    }

    /// Forget the context past `positions` (a reset or a restored snapshot).
    pub(super) fn truncate(&mut self, positions: usize) {
        self.context = self.context.min(positions);
    }
}

/// `GroupedDynamicCausalConv.prepare`: project `input`'s dynamic taps into
/// `selector.dynamic`, then convolve `input` with the first halves into
/// `selector.conv`.
#[allow(clippy::too_many_arguments)]
fn conv_prepare(
    functions: &Functions,
    stream: &Arc<CudaStream>,
    gemm: &mut GemmScratch,
    selector: &mut Selector,
    conv: &DynamicConv,
    input: &CudaSlice<f32>,
    rows: usize,
    hidden: u32,
) -> Result<(), BackendError> {
    Drafter::w8(
        functions,
        stream,
        gemm,
        &conv.projection,
        input,
        rows,
        &mut selector.dynamic,
    )?;
    conv_half(functions, stream, selector, conv, input, rows, hidden, 0)
}

/// `GroupedDynamicCausalConv.finish`: convolve `branch` with the second halves
/// of the taps [`conv_prepare`] projected, into `selector.conv`.
fn conv_finish(
    functions: &Functions,
    stream: &Arc<CudaStream>,
    selector: &mut Selector,
    conv: &DynamicConv,
    branch: &CudaSlice<f32>,
    rows: usize,
    hidden: u32,
) -> Result<(), BackendError> {
    conv_half(functions, stream, selector, conv, branch, rows, hidden, 1)
}

#[allow(clippy::too_many_arguments)]
fn conv_half(
    functions: &Functions,
    stream: &Arc<CudaStream>,
    selector: &mut Selector,
    conv: &DynamicConv,
    input: &CudaSlice<f32>,
    rows: usize,
    hidden: u32,
    half: usize,
) -> Result<(), BackendError> {
    let params = selector.params;
    let kernel = params.conv_kernel;
    let groups = hidden as usize / params.conv_group;
    let taps = 2 * kernel * groups;
    let base_len = kernel * hidden as usize;
    let base = conv.base.slice(half * base_len..(half + 1) * base_len);
    grouped_conv(
        &functions.grouped_conv,
        stream,
        input,
        &selector.dynamic.slice(..),
        to_u32(taps, "conv taps")?,
        to_u32(half * kernel * groups, "conv taps")?,
        &base,
        &mut selector.conv,
        rows,
        hidden,
        to_u32(params.conv_group, "conv group")?,
        to_u32(kernel, "conv kernel")?,
    )
}

/// Launch `dflash_grouped_conv` (see `dflash.cu`).
#[allow(clippy::too_many_arguments)]
fn grouped_conv(
    function: &CudaFunction,
    stream: &CudaStream,
    input: &CudaSlice<f32>,
    dynamic: &CudaView<'_, f32>,
    dynamic_stride: u32,
    dynamic_offset: u32,
    base: &CudaView<'_, f32>,
    out: &mut CudaSlice<f32>,
    rows: usize,
    hidden: u32,
    group: u32,
    kernel: u32,
) -> Result<(), BackendError> {
    let rows_u32 = to_u32(rows, "conv rows")?;
    let mut builder = stream.launch_builder(function);
    builder
        .arg(input)
        .arg(dynamic)
        .arg(&dynamic_stride)
        .arg(&dynamic_offset)
        .arg(base)
        .arg(out)
        .arg(&rows_u32)
        .arg(&hidden)
        .arg(&group)
        .arg(&kernel);
    run(
        &mut builder,
        elementwise(rows * hidden as usize),
        "launch dflash_grouped_conv",
    )
}

/// The selector's two-stage top-k scratch: `[rows, TOPK_CHUNKS, k]` then
/// `[rows, k]`.
struct CandidateScratch<'a> {
    chunk_value: &'a mut CudaSlice<f32>,
    chunk_index: &'a mut CudaSlice<u32>,
    top_value: &'a mut CudaSlice<f32>,
    top_index: &'a mut CudaSlice<u32>,
}

/// The selector's codebooks (bf16 `[vocab, rank]`) and candidate count.
struct SelectorWeights<'a> {
    predecessor: &'a CudaSlice<u16>,
    successor: &'a CudaSlice<u16>,
    rank: usize,
    top_k: usize,
}

/// `CandidateSelector.select` at temperature 0: the top-k of each of `rows`
/// logits rows (`[rows, vocab]`), then the greedy path from `anchor` scored with
/// the `projected` hidden rows (`[rows, rank]`), into `tokens[..rows]`.
#[allow(clippy::too_many_arguments)]
fn select_candidates(
    functions: &Functions,
    stream: &CudaStream,
    scratch: &mut CandidateScratch<'_>,
    weights: &SelectorWeights<'_>,
    logits: &CudaView<'_, f32>,
    vocab: usize,
    rows: usize,
    anchor: u32,
    projected: &CudaView<'_, f32>,
    tokens: &mut cudarc::driver::CudaViewMut<'_, u32>,
) -> Result<(), BackendError> {
    let k = weights.top_k;
    if rows == 0 {
        return Ok(());
    }
    if k == 0
        || k > 32
        || vocab < k
        || logits.len() < rows * vocab
        || projected.len() < rows * weights.rank
        || tokens.len() < rows
        || scratch.chunk_value.len() < rows * TOPK_CHUNKS * k
        || scratch.top_value.len() < rows * k
    {
        return Err(invalid("malformed DFlash2 candidate selection"));
    }
    let k_u32 = to_u32(k, "top-k")?;
    let rows_u32 = to_u32(rows, "rows")?;
    let vocab_u32 = to_u32(vocab, "vocab")?;
    let chunk_len = to_u32(vocab.div_ceil(TOPK_CHUNKS), "chunk")?;
    let null = 0u64;
    let mut builder = stream.launch_builder(&functions.topk);
    builder
        .arg(logits)
        .arg(&null)
        .arg(&vocab_u32)
        .arg(&vocab_u32)
        .arg(&chunk_len)
        .arg(&k_u32)
        .arg(&mut *scratch.chunk_value)
        .arg(&mut *scratch.chunk_index);
    run(
        &mut builder,
        LaunchConfig {
            grid_dim: (TOPK_CHUNKS as u32, rows_u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
        "launch dflash_topk (chunks)",
    )?;
    let merged = to_u32(TOPK_CHUNKS * k, "merged candidates")?;
    let mut builder = stream.launch_builder(&functions.topk);
    builder
        .arg(&*scratch.chunk_value)
        .arg(&*scratch.chunk_index)
        .arg(&merged)
        .arg(&merged)
        .arg(&merged)
        .arg(&k_u32)
        .arg(&mut *scratch.top_value)
        .arg(&mut *scratch.top_index);
    run(
        &mut builder,
        LaunchConfig {
            grid_dim: (1, rows_u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
        "launch dflash_topk (merge)",
    )?;
    let rank = to_u32(weights.rank, "rank")?;
    let mut builder = stream.launch_builder(&functions.select_path);
    builder
        .arg(&*scratch.top_value)
        .arg(&*scratch.top_index)
        .arg(projected)
        .arg(&rank)
        .arg(weights.predecessor)
        .arg(weights.successor)
        .arg(&anchor)
        .arg(tokens)
        .arg(&rows_u32)
        .arg(&k_u32)
        .arg(&rank);
    run(
        &mut builder,
        LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32 * k_u32, 1, 1),
            shared_mem_bytes: 0,
        },
        "launch dflash_select_path",
    )
}

/// `out = x / rms(x) * w` per row (Qwen3's plain-weight norm), after
/// `residual += branch` when `add`.
#[allow(clippy::too_many_arguments)]
fn plain_rmsnorm(
    stream: &CudaStream,
    kernel: &CudaFunction,
    residual: &mut CudaSlice<f32>,
    branch: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    normalized: &mut CudaSlice<f32>,
    n: usize,
    eps: f32,
    add: bool,
    rows: usize,
) -> Result<(), BackendError> {
    let n = to_i32(n, "hidden")?;
    let add = i32::from(add);
    let one_plus = 0i32;
    let mut builder = stream.launch_builder(kernel);
    builder
        .arg(residual)
        .arg(branch)
        .arg(weight)
        .arg(normalized)
        .arg(&n)
        .arg(&eps)
        .arg(&add)
        .arg(&one_plus);
    run(
        &mut builder,
        LaunchConfig {
            grid_dim: (to_u32(rows, "rows")?, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        },
        "launch drafter rmsnorm",
    )
}

impl CudaBackend {
    /// `dflash_grouped_conv` on host data, for gating it against the reference
    /// `_grouped_dynamic_convolve`: `x` is `[rows, hidden]`, `dynamic` rows of
    /// `dynamic_stride` with this half's `[kernel, groups]` taps at
    /// `dynamic_offset`, `base` this half's `[kernel, hidden]`.
    ///
    /// # Errors
    /// Rejects inconsistent lengths, or returns a driver failure.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_grouped_conv(
        &self,
        x: &[f32],
        dynamic: &[f32],
        dynamic_stride: usize,
        dynamic_offset: usize,
        base: &[f32],
        hidden: usize,
        group: usize,
        kernel: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let groups = hidden.checked_div(group).unwrap_or(0);
        let rows = x.len().checked_div(hidden).unwrap_or(0);
        if groups == 0
            || !hidden.is_multiple_of(group)
            || rows == 0
            || x.len() != rows * hidden
            || base.len() != kernel * hidden
            || dynamic_offset + kernel * groups > dynamic_stride
            || dynamic.len() != rows * dynamic_stride
        {
            return Err(invalid("malformed grouped convolution test input"));
        }
        let functions = Functions::load(&self.dflash_module)?;
        let upload = |host: &[f32]| {
            self.stream
                .clone_htod(host)
                .map_err(|error| driver_err("upload convolution test input", &error))
        };
        let input = upload(x)?;
        let taps = upload(dynamic)?;
        let base = upload(base)?;
        let mut out = self
            .stream
            .alloc_zeros::<f32>(x.len())
            .map_err(|error| alloc_or_backend("allocate test output", &error, x.len() * 4))?;
        grouped_conv(
            &functions.grouped_conv,
            &self.stream,
            &input,
            &taps.slice(..),
            to_u32(dynamic_stride, "stride")?,
            to_u32(dynamic_offset, "offset")?,
            &base.slice(..),
            &mut out,
            rows,
            to_u32(hidden, "hidden")?,
            to_u32(group, "group")?,
            to_u32(kernel, "kernel")?,
        )?;
        let mut host = vec![0.0f32; x.len()];
        self.stream
            .memcpy_dtoh(&out, &mut host)
            .map_err(|error| driver_err("read convolution test output", &error))?;
        Ok(host)
    }

    /// DFlash2's greedy candidate selection on host data, for gating it against
    /// the reference `CandidateSelector.select`: `logits` `[rows, vocab]`,
    /// `projected` `[rows, rank]`, codebooks `[vocab, rank]` (rounded to bf16
    /// as the drafter stores them). Returns the drafted tokens and each row's
    /// top-k candidates, best first.
    ///
    /// # Errors
    /// Rejects inconsistent lengths, or returns a driver failure.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_select_candidates(
        &self,
        logits: &[f32],
        vocab: usize,
        top_k: usize,
        projected: &[f32],
        rank: usize,
        predecessor: &[f32],
        successor: &[f32],
        anchor: u32,
    ) -> Result<(Vec<u32>, Vec<u32>), BackendError> {
        let rows = logits.len().checked_div(vocab).unwrap_or(0);
        if rows == 0
            || logits.len() != rows * vocab
            || projected.len() != rows * rank
            || predecessor.len() != vocab * rank
            || successor.len() != vocab * rank
            || anchor as usize >= vocab
        {
            return Err(invalid("malformed candidate selection test input"));
        }
        let functions = Functions::load(&self.dflash_module)?;
        let upload = |host: &[f32]| {
            self.stream
                .clone_htod(host)
                .map_err(|error| driver_err("upload selection test input", &error))
        };
        let codebook = |host: &[f32]| {
            let bits: Vec<u16> = host
                .iter()
                .map(|&value| half::bf16::from_f32(value).to_bits())
                .collect();
            self.stream
                .clone_htod(&bits)
                .map_err(|error| driver_err("upload selection test codebook", &error))
        };
        let logits_device = upload(logits)?;
        let projected_device = upload(projected)?;
        let predecessor = codebook(predecessor)?;
        let successor = codebook(successor)?;
        let zeros_f32 = |len: usize| {
            self.stream
                .alloc_zeros::<f32>(len.max(1))
                .map_err(|error| alloc_or_backend("allocate selection scratch", &error, len * 4))
        };
        let zeros_u32 = |len: usize| {
            self.stream
                .alloc_zeros::<u32>(len.max(1))
                .map_err(|error| alloc_or_backend("allocate selection scratch", &error, len * 4))
        };
        let mut chunk_value = zeros_f32(rows * TOPK_CHUNKS * top_k)?;
        let mut chunk_index = zeros_u32(rows * TOPK_CHUNKS * top_k)?;
        let mut top_value = zeros_f32(rows * top_k)?;
        let mut top_index = zeros_u32(rows * top_k)?;
        let mut tokens = zeros_u32(rows)?;
        select_candidates(
            &functions,
            &self.stream,
            &mut CandidateScratch {
                chunk_value: &mut chunk_value,
                chunk_index: &mut chunk_index,
                top_value: &mut top_value,
                top_index: &mut top_index,
            },
            &SelectorWeights {
                predecessor: &predecessor,
                successor: &successor,
                rank,
                top_k,
            },
            &logits_device.slice(..),
            vocab,
            rows,
            anchor,
            &projected_device.slice(..),
            &mut tokens.slice_mut(..),
        )?;
        let mut drafted = vec![0u32; rows];
        let mut candidates = vec![0u32; rows * top_k];
        self.stream
            .memcpy_dtoh(&tokens.slice(..rows), &mut drafted)
            .map_err(|error| driver_err("read selection test tokens", &error))?;
        self.stream
            .memcpy_dtoh(&top_index.slice(..rows * top_k), &mut candidates)
            .map_err(|error| driver_err("read selection test candidates", &error))?;
        Ok((drafted, candidates))
    }
}
