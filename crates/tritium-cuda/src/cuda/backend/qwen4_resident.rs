//! Device-resident Qwen4-MoE (Qwen4-35B-A3B) decode executor.
//!
//! One decode step runs the whole model on the device: the 4-stream
//! hyper-connection state, the per-layer n-gram embedding (PLE), Gated DeltaNet
//! and gated-attention mixers, the routed and shared experts, the final mixer, the
//! language head and the greedy argmax. The host supplies only what lives on the
//! host -- the token's embedding row and its gathered PLE table rows -- and reads
//! back the four bytes of the next token.
//!
//! **Plan, then replay.** The executor builds its step once, at build time, as a
//! flat list of raw kernel launches over device addresses that never change (every
//! buffer is allocated once; the decode position is read on the device from
//! `ctrl[0]`). The same list runs eagerly or, by default, captured into a CUDA graph
//! and replayed, which removes the per-launch host cost of ~750 launches a token.
//!
//! **Weights.** Ternary projections are resident SALT V2 B3 tensors served by the
//! row-stream GEMV (`salt_v2_stream_f32_multi`); each layer's 256 routed experts
//! plus its shared expert are ONE stacked tensor per projection (the shared expert
//! is expert `num_experts`), run by `salt_v2_stream_f32_experts` over the top-k ids
//! the router leaves on the device and the fixed shared id. A checkpoint may keep
//! mixer projections and the shared expert at 8 bits instead
//! ([`Qwen4Q8ResidentTensor`], ggml-style Q8_0: int8 codes, an f16 scale per 32
//! columns, `q4r_gemv_q8_warp` / `q4r_gemv_q8_warp_rows`); a Q8_0 shared expert
//! leaves the stack, which then holds the routed experts only, and writes the
//! shared slot's gate|up and down outputs directly. Everything the
//! checkpoint keeps in bf16 (hyper-connection mixers, router, DeltaNet `a`/`b`, the
//! PLE projections, `lm_head`) stays bf16 on the device and runs on a bf16 GEMV.
//!
//! **Numerics.** Fast tier, like the Qwen3.5 executor: tree reductions, CUDA
//! transcendentals, f32 accumulation. Gated on relative error and greedy agreement
//! against the host `Qwen4MoeTextRunner`, not on equality.
//!
//! **Attention.** The checkpoint's indexed (QSA) attention selects every token
//! while the context fits its budget, so dense attention is exact there:
//! [`CudaBackend::build_qwen4_resident`] allocates at most
//! [`QWEN4_RESIDENT_MAX_CONTEXT`] positions and runs dense attention. Past the
//! budget, [`CudaBackend::build_qwen4_resident_qsa`] (the builder
//! [`CudaBackend::build_qwen4_resident_with`] with [`Qwen4ResidentOptions::qsa`])
//! adds each attention layer's QSA indexer (`q4r_qsa_*` kernels: indexer queries, pooled block keys, block
//! scores, an exact top-k and attention over the selection) for contexts up to
//! [`QWEN4_RESIDENT_QSA_MAX_CONTEXT`].

use std::sync::Arc;

use super::qwen4_rotation::{
    DeviceRotation, Qwen4ResidentLayerRotation, Qwen4ResidentRotation, RotationScratch,
};
use super::salt_v2_runtime::{
    SALT_STREAM_DESCRIPTOR_WORDS, salt_stream_descriptor, salt_v2_stream_dispatch,
};
use super::*;

mod checkpoint;
mod elastic;
mod lowrank;
use lowrank::{LayerCorrections, LowRank, Site};
pub use lowrank::{
    QWEN4_RESIDENT_LOWRANK_MAX_RANK, Qwen4LowRankResidentTensor, Qwen4LowRankTarget,
    Qwen4ResidentCorrection,
};
#[cfg(feature = "qsa-half")]
mod feedback;
mod mtp;
mod qsa_probe;
mod screen;
mod verify;

/// Largest context the executor allocates KV for: the checkpoint's QSA indexer
/// budget, past which dense attention is no longer the model's attention.
pub const QWEN4_RESIDENT_MAX_CONTEXT: usize = 2048;

/// Largest context [`CudaBackend::build_qwen4_resident_qsa`] accepts (the
/// checkpoint's `max_position_embeddings`); device memory is the practical limit.
pub const QWEN4_RESIDENT_QSA_MAX_CONTEXT: usize = 1 << 20;

/// Columns per Q8_0 scale.
pub const QWEN4_Q8_BLOCK: usize = 32;

/// A Q8_0 projection resident on the device: int8 codes `[rows, columns]`
/// row-major and one f16 scale per 32 columns (`[rows, columns / 32]`); the weight
/// is `code * scale`. Built by [`CudaBackend::upload_qwen4_q8`].
pub struct Qwen4Q8ResidentTensor {
    codes: CudaSlice<u8>,
    scales: CudaSlice<u16>,
    rows: usize,
    columns: usize,
}

impl core::fmt::Debug for Qwen4Q8ResidentTensor {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Qwen4Q8ResidentTensor")
            .field("rows", &self.rows)
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

impl Qwen4Q8ResidentTensor {
    /// Output rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input columns.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Device bytes held: the codes plus the scales.
    #[must_use]
    pub const fn device_bytes(&self) -> usize {
        self.rows * self.columns + self.rows * (self.columns / QWEN4_Q8_BLOCK) * 2
    }
}

/// A projection of the resident model: ternary or Q8_0.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Qwen4ResidentLinear {
    /// A resident SALT V2 B3 tensor (row-stream GEMV).
    Ternary(Arc<SaltV2ResidentTensor>),
    /// A Q8_0 tensor (`q4r_gemv_q8_warp`).
    Q8(Arc<Qwen4Q8ResidentTensor>),
}

impl Qwen4ResidentLinear {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Ternary(tensor) => (tensor.rows, tensor.columns),
            Self::Q8(tensor) => (tensor.rows, tensor.columns),
        }
    }
}

/// A shared expert kept at Q8_0, outside the stacked expert tensors.
#[derive(Debug, Clone)]
pub struct Qwen4ResidentSharedExpert {
    /// `[2 * I, H]`: the gate rows, then the up rows.
    pub gate_up: Arc<Qwen4Q8ResidentTensor>,
    /// `[H, I]`.
    pub down: Arc<Qwen4Q8ResidentTensor>,
}

impl CudaBackend {
    /// Upload a Q8_0 projection: `codes` `[rows, columns]` (int8 as bytes) and
    /// `scales` `[rows, columns / 32]` (f16 bits).
    ///
    /// # Errors
    /// `columns` not a positive multiple of 32, buffer lengths that disagree with
    /// the shape, or a device allocation failure.
    pub fn upload_qwen4_q8(
        &self,
        rows: usize,
        columns: usize,
        codes: &[u8],
        scales: &[u16],
    ) -> Result<Qwen4Q8ResidentTensor, BackendError> {
        if rows == 0
            || columns == 0
            || !columns.is_multiple_of(QWEN4_Q8_BLOCK)
            || i32::try_from(rows).is_err()
            || i32::try_from(columns).is_err()
            || codes.len() != rows * columns
            || scales.len() != rows * (columns / QWEN4_Q8_BLOCK)
        {
            return Err(invalid(format!(
                "Q8_0 tensor {rows}x{columns}: {} codes / {} scales do not fit",
                codes.len(),
                scales.len()
            )));
        }
        Ok(Qwen4Q8ResidentTensor {
            codes: self
                .stream
                .clone_htod(codes)
                .map_err(|error| alloc_or_backend("upload Q8_0 codes", &error, codes.len()))?,
            scales: self.stream.clone_htod(scales).map_err(|error| {
                alloc_or_backend("upload Q8_0 scales", &error, scales.len() * 2)
            })?,
            rows,
            columns,
        })
    }
}

/// Hyper-connection weights of one sublayer (or the final mixer).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ResidentHyperSpec<'a> {
    /// `hc_norm.weight`, `[C * H]`, zero-centred (`1 + w`).
    pub norm: &'a [f32],
    /// `input_mix_weight_down`, bf16 bits `[r, C * H]`.
    pub down: &'a [u16],
    /// `input_mix_weight_up`, bf16 bits `[C * H, r]`.
    pub up: &'a [u16],
    /// `block_inject_weight`, bf16 bits `[C, C * H]`; `None` for the final mixer.
    pub inject: Option<&'a [u16]>,
}

/// One token mixer's weights.
#[derive(Debug)]
#[non_exhaustive]
pub enum Qwen4ResidentMixerSpec<'a> {
    /// Gated DeltaNet (`linear_attention`), sigmoid output gate.
    DeltaNet {
        /// `[conv_width, H]`: query, key and value.
        qkv: Qwen4ResidentLinear,
        /// `[value_width, H]`: the output gate `z`.
        z: Qwen4ResidentLinear,
        /// bf16 bits `[2 * value_heads, H]`: the `b` rows, then the `a` rows.
        ba: &'a [u16],
        /// `[H, value_width]`.
        out: Qwen4ResidentLinear,
        /// `[conv_width, conv_kernel]` depthwise taps.
        conv_weight: &'a [f32],
        /// `[value_head_dim]` gated-norm weight, applied directly.
        norm_weight: &'a [f32],
        /// `[value_heads]`.
        dt_bias: &'a [f32],
        /// `[value_heads]`.
        a_log: &'a [f32],
    },
    /// Gated GQA attention, computed densely.
    Attention {
        /// `[2 * heads * head_dim, H]`: query and gate interleaved per head.
        q: Qwen4ResidentLinear,
        /// `[kv_heads * head_dim, H]`.
        k: Qwen4ResidentLinear,
        /// `[kv_heads * head_dim, H]`.
        v: Qwen4ResidentLinear,
        /// `[H, heads * head_dim]`.
        o: Qwen4ResidentLinear,
        /// `[head_dim]` zero-centred query head norm.
        q_norm: &'a [f32],
        /// `[head_dim]` zero-centred key head norm.
        k_norm: &'a [f32],
    },
}

/// One decoder layer.
#[derive(Debug)]
pub struct Qwen4ResidentLayerSpec<'a> {
    /// Hyper-connection around the mixer (with inject weights).
    pub attn_hc: Qwen4ResidentHyperSpec<'a>,
    /// The token mixer.
    pub mixer: Qwen4ResidentMixerSpec<'a>,
    /// Hyper-connection around the MoE block (with inject weights).
    pub mlp_hc: Qwen4ResidentHyperSpec<'a>,
    /// bf16 bits `[experts + 1, H]`: the router rows, then `shared_expert_gate`.
    pub router: &'a [u16],
    /// `[(experts + 1) * 2 * I, H]`: every expert's gate rows then up rows, the
    /// shared expert last (`[experts * 2 * I, H]` when `shared_expert` is set).
    pub experts_gate_up: Arc<SaltV2ResidentTensor>,
    /// `[(experts + 1) * H, I]`: every expert's down projection, shared last
    /// (`[experts * H, I]` when `shared_expert` is set).
    pub experts_down: Arc<SaltV2ResidentTensor>,
    /// The shared expert at Q8_0 outside the stack, or `None` when it is the
    /// stack's last expert.
    pub shared_expert: Option<Qwen4ResidentSharedExpert>,
    /// Low-rank corrections `y += U (V x)` of this layer's projections (the
    /// `lowrank-correction` checkpoint extension), at most one per target.
    pub lowrank_corrections: Vec<Qwen4ResidentCorrection>,
}

/// The per-layer n-gram embedding block (dense parameters; the table stays on
/// the host and the caller supplies each token's gathered rows).
#[derive(Debug)]
pub struct Qwen4ResidentPleSpec<'a> {
    /// Zero-based decoder layer the block runs before.
    pub layer: usize,
    /// Width `E` of the gathered embedding (`ngram heads * head dim`).
    pub embed_dim: usize,
    /// bf16 bits `[C * H + H, E]`: `key_proj` rows, then `value_proj` rows.
    pub kv_proj: &'a [u16],
    /// `[C * H]` zero-centred norms.
    pub norm_key: &'a [f32],
    /// `[C * H]`.
    pub norm_query: &'a [f32],
    /// `[C * H]`.
    pub norm_conv: &'a [f32],
    /// `[C * H, kernel]` depthwise taps; tap `kernel - 1` is the current token.
    pub conv_weight: &'a [f32],
    /// Conv taps.
    pub kernel: usize,
    /// Conv dilation (`ngram_size`).
    pub dilation: usize,
}

/// One attention layer's QSA indexer (`self_attn.indexer.*`, kept in bf16 by the
/// exporter).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ResidentIndexerSpec<'a> {
    /// `index_qk_proj.weight`, bf16 bits `[(heads + 1) * head_dim, H]`: the query
    /// heads' rows, then the key's.
    pub qk_proj: &'a [u16],
    /// `q_layernorm.weight`, `[head_dim]`, zero-centred.
    pub q_norm: &'a [f32],
    /// `k_layernorm.weight`, `[head_dim]`, zero-centred.
    pub k_norm: &'a [f32],
}

/// The QSA indexers of a model (see `tritium-nn`'s `Qwen4QsaIndexer` for the
/// algorithm): each query keeps the `budget / compress_ratio` highest-scoring
/// complete blocks of `compress_ratio` tokens plus its own unfinished block.
#[derive(Debug)]
pub struct Qwen4ResidentQsaSpec<'a> {
    /// Indexer query heads.
    pub heads: usize,
    /// Indexer head width (a multiple of 32, at least the attention rotary width;
    /// the indexer rotates the same prefix with the same frequencies).
    pub head_dim: usize,
    /// Tokens a query keeps (`indexer_budget`), a multiple of `compress_ratio`.
    pub budget: usize,
    /// Tokens per block (`indexer_compress_ratio`).
    pub compress_ratio: usize,
    /// One entry per decoder layer: `Some` on exactly the attention layers.
    pub indexers: Vec<Option<Qwen4ResidentIndexerSpec<'a>>>,
}

impl Qwen4ResidentQsaSpec<'_> {
    /// Blocks a query keeps.
    const fn block_budget(&self) -> usize {
        self.budget / self.compress_ratio
    }

    /// Most tokens one query attends to: `budget + compress_ratio - 1`.
    const fn max_selected(&self) -> usize {
        self.budget + self.compress_ratio - 1
    }
}

/// The optional parts of a resident build that are not weights, for
/// [`CudaBackend::build_qwen4_resident_with`]. The default is the dense,
/// unrotated executor of [`CudaBackend::build_qwen4_resident`]. (Weight-borne
/// extensions, Q8_0 linears, expert extra planes and low-rank corrections,
/// travel in the [`Qwen4ResidentSpec`] itself.) Every combination is supported.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ResidentOptions<'s, 'a> {
    /// QSA (indexed) attention past the indexer budget: `None` runs dense
    /// attention with the context capped at [`QWEN4_RESIDENT_MAX_CONTEXT`].
    pub qsa: Option<&'s Qwen4ResidentQsaSpec<'a>>,
    /// Online input rotations (`hadamard-rotation`): empty, or one entry per
    /// layer. A rotated site's ternary projections (expert extra planes
    /// included: they are rows of the same ragged stack) read `R x` from
    /// scratch; Q8_0 projections, low-rank corrections and every other reader
    /// of the site's input keep reading `x`.
    pub rotations: &'s [Qwen4ResidentLayerRotation],
}

/// Everything the executor needs, borrowed for the build.
#[derive(Debug)]
pub struct Qwen4ResidentSpec<'a> {
    /// Hidden width `H`.
    pub hidden: usize,
    /// Hyper-connection streams `C`.
    pub hc_count: usize,
    /// Hyper-connection low rank `r` (a multiple of 256).
    pub lowrank: usize,
    /// Vocabulary.
    pub vocab: usize,
    /// RMSNorm epsilon shared by every norm.
    pub rms_norm_eps: f32,
    /// Decoder layers, in order.
    pub layers: Vec<Qwen4ResidentLayerSpec<'a>>,
    /// `hyper_connection_mixer` (no inject).
    pub final_mixer: Qwen4ResidentHyperSpec<'a>,
    /// bf16 bits `[vocab, H]`.
    pub lm_head: &'a [u16],
    /// The PLE block, if the model has one.
    pub ple: Option<Qwen4ResidentPleSpec<'a>>,
    /// DeltaNet query/key heads.
    pub deltanet_key_heads: usize,
    /// DeltaNet value heads.
    pub deltanet_value_heads: usize,
    /// DeltaNet query/key head width.
    pub deltanet_key_head_dim: usize,
    /// DeltaNet value head width.
    pub deltanet_value_head_dim: usize,
    /// DeltaNet conv taps.
    pub deltanet_conv_kernel: usize,
    /// Attention query heads.
    pub attention_heads: usize,
    /// Attention key/value heads.
    pub attention_kv_heads: usize,
    /// Attention head width.
    pub attention_head_dim: usize,
    /// Rotated prefix of each head (NeoX half rotation).
    pub attention_rotary_dim: usize,
    /// RoPE base.
    pub rope_theta: f32,
    /// Routed experts.
    pub experts: usize,
    /// Experts per token.
    pub top_k: usize,
    /// Expert (and shared expert) intermediate width `I`.
    pub expert_intermediate: usize,
    /// Context to allocate, at most [`QWEN4_RESIDENT_MAX_CONTEXT`].
    pub max_context: usize,
    /// Record the hyper-connection state after every layer (a parity aid; adds
    /// one copy per layer and turns the fused residual updates into separate
    /// launches).
    pub capture_layers: bool,
}

/// One kernel argument, held by value so a launch can point at it.
#[derive(Clone, Copy, Debug)]
enum Arg {
    Ptr(sys::CUdeviceptr),
    I32(i32),
    U32(u32),
    F32(f32),
}

/// A per-token time breakdown: `(phase, milliseconds, launches)` per phase, and
/// the total milliseconds.
pub type Qwen4ResidentProfile = (Vec<(Qwen4ResidentPhase, f64, usize)>, f64);

/// What a launch belongs to, for the per-token time breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Qwen4ResidentPhase {
    /// Stream init, inject, hyper-connection norms and mixers.
    HyperConnection,
    /// The PLE block.
    Ple,
    /// DeltaNet ternary projections.
    DeltaNetProjection,
    /// DeltaNet conv, gating, recurrence and gated norm.
    DeltaNetCore,
    /// Attention ternary projections.
    AttentionProjection,
    /// Attention prep, scores and output gate.
    AttentionCore,
    /// Router GEMV and top-k.
    Router,
    /// Routed + shared expert GEMVs.
    Experts,
    /// Expert SwiGLU and the MoE combine.
    MoeGlue,
    /// `lm_head`.
    Head,
    /// Greedy argmax.
    Argmax,
    /// Per-layer state copies.
    Capture,
}

#[derive(Clone)]
enum Op {
    Launch {
        function: sys::CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: Vec<Arg>,
        phase: Qwen4ResidentPhase,
    },
    Copy {
        dst: sys::CUdeviceptr,
        src: sys::CUdeviceptr,
        bytes: usize,
    },
}

impl Op {
    fn phase(&self) -> Qwen4ResidentPhase {
        match self {
            Self::Launch { phase, .. } => *phase,
            Self::Copy { .. } => Qwen4ResidentPhase::Capture,
        }
    }

    fn run(&self, stream: sys::CUstream) -> Result<(), BackendError> {
        match self {
            Self::Launch {
                function,
                grid,
                block,
                shared,
                args,
                ..
            } => {
                let mut params: Vec<*mut c_void> = args
                    .iter()
                    .map(|arg| match arg {
                        Arg::Ptr(value) => pp(value),
                        Arg::I32(value) => pp(value),
                        Arg::U32(value) => pp(value),
                        Arg::F32(value) => pp(value),
                    })
                    .collect();
                raw_launch(*function, *grid, *block, *shared, stream, &mut params)
            }
            Self::Copy { dst, src, bytes } => {
                // SAFETY: both addresses are executor-owned device buffers of at
                // least `bytes` bytes that outlive every replay of this op.
                #[allow(unsafe_code)]
                unsafe { result::memcpy_dtod_async(*dst, *src, *bytes, stream) }
                    .map_err(|error| driver_err("Qwen4 resident capture copy", &error))
            }
        }
    }
}

struct AppendDma {
    prep: sys::CUfunction,
    rows: [CudaSlice<u16>; 2],
    bytes: [usize; 2],
}

impl AppendDma {
    // Only batched append launches are redirected. Decode stays on its
    // original graph. The absolute position still drives rotary embeddings.
    fn redirect(
        &self,
        ops: &[Op],
        stream: &CudaStream,
        start: usize,
        count: usize,
    ) -> Result<Vec<Op>, BackendError> {
        let mut out = Vec::with_capacity(ops.len());
        for op in ops {
            let Op::Launch { function, args, .. } = op else {
                out.push(op.clone());
                continue;
            };
            if *function != self.prep {
                out.push(op.clone());
                continue;
            }
            let mut local = op.clone();
            let Op::Launch { args: fields, .. } = &mut local else {
                unreachable!()
            };
            let Some(Arg::I32(kv)) = fields.get_mut(12) else {
                return Err(invalid("bad DMA prep arguments"));
            };
            *kv |= 1 << 29;
            for i in 0..2 {
                fields[8 + i] = Arg::Ptr(dptr(&self.rows[i], stream));
            }
            out.push(local);
            for i in 0..2 {
                let Arg::Ptr(dst) = args[8 + i] else {
                    return Err(invalid("missing mapped KV destination"));
                };
                let bytes = self.bytes[i] * count;
                if bytes > self.rows[i].len() * 2 {
                    return Err(invalid("DMA append exceeds staging capacity"));
                }
                out.push(Op::Copy {
                    dst: dst + (self.bytes[i] * start) as u64,
                    src: dptr(&self.rows[i], stream),
                    bytes,
                });
            }
        }
        Ok(out)
    }
}

struct StageTransfer {
    stream: Arc<CudaStream>,
    anchor_ready: cudarc::driver::CudaEvent,
    rows_ready: cudarc::driver::CudaEvent,
    stage: sys::CUfunction,
    attention: sys::CUfunction,
}

// Both streams read the completed first row. The transfer stream writes
// only later rows. Join before consuming them or reusing the scratch.
fn run_overlapped(
    ops: &[Op],
    compute: &CudaStream,
    plan: &StageTransfer,
) -> Result<(), BackendError> {
    let transfer = &plan.stream;
    let mut iter = ops.iter();
    while let Some(op) = iter.next() {
        if !matches!(op, Op::Launch{function,args,..} if *function==plan.stage && matches!(args.last(),Some(Arg::I32(n)) if *n<0))
        {
            op.run(compute.cu_stream())?;
            continue;
        }
        let att = iter
            .next()
            .ok_or_else(|| invalid("missing staged attention"))?;
        let Op::Launch {
            function,
            grid,
            block,
            shared,
            args,
            ..
        } = att
        else {
            return Err(invalid("expected attention launch"));
        };
        if *function != plan.attention || grid.1 < 2 {
            return Err(invalid("unexpected staged attention"));
        }
        let mut rest = args.clone();
        let Some(Arg::I32(heads)) = rest.get_mut(6) else {
            return Err(invalid("missing head count"));
        };
        *heads = -*heads;
        let launch = |rows, args| {
            Op::Launch {
                function: *function,
                grid: (grid.0, rows, grid.2),
                block: *block,
                shared: *shared,
                args,
                phase: Qwen4ResidentPhase::AttentionCore,
            }
            .run(compute.cu_stream())
        };
        plan.anchor_ready
            .record(compute)
            .and_then(|()| transfer.wait(&plan.anchor_ready))
            .map_err(|e| driver_err("anchor ready", &e))?;
        let result = op
            .run(transfer.cu_stream())
            .and_then(|()| launch(1, args.clone()))
            .and_then(|()| {
                plan.rows_ready
                    .record(transfer)
                    .and_then(|()| compute.wait(&plan.rows_ready))
                    .map_err(|e| driver_err("stage ready", &e))
            });
        if result.is_err() {
            let _ = transfer.synchronize();
        }
        result?;
        launch(grid.1 - 1, rest)?;
    }
    Ok(())
}

/// A launch dimension, size or argument of the batched prefill plan that depends
/// on the chunk's token count.
type RowsFn<T> = Box<dyn Fn(usize) -> T>;

/// One argument of a batched prefill launch.
enum RowsArg {
    Fixed(Arg),
    Rows(RowsFn<Arg>),
}

/// One launch of the batched prefill plan, instantiated per chunk size.
struct RowsOp {
    function: sys::CUfunction,
    grid: RowsFn<(u32, u32, u32)>,
    block: (u32, u32, u32),
    shared: RowsFn<u32>,
    args: Vec<RowsArg>,
    phase: Qwen4ResidentPhase,
}

impl RowsOp {
    fn instantiate(&self, m: usize) -> Op {
        Op::Launch {
            function: self.function,
            grid: (self.grid)(m),
            block: self.block,
            shared: (self.shared)(m),
            args: self
                .args
                .iter()
                .map(|arg| match arg {
                    RowsArg::Fixed(value) => *value,
                    RowsArg::Rows(value) => value(m),
                })
                .collect(),
            phase: self.phase,
        }
    }
}

/// `ceil(m / per)` as a grid dimension, at least 1.
fn per_rows(m: usize, per: usize) -> u32 {
    u32::try_from(m.div_ceil(per).max(1)).unwrap_or(u32::MAX)
}

/// `m * factor` as an `i32` kernel argument.
fn rows_i32(factor: usize) -> RowsArg {
    RowsArg::Rows(Box::new(move |m| {
        Arg::I32(i32::try_from(m * factor).unwrap_or(i32::MAX))
    }))
}

/// `m * factor` as a `u32` kernel argument.
fn rows_u32(factor: usize) -> RowsArg {
    RowsArg::Rows(Box::new(move |m| {
        Arg::U32(u32::try_from(m * factor).unwrap_or(u32::MAX))
    }))
}

/// Tokens one batched prefill chunk takes (the activation buffers are sized for
/// it once, at build).
pub const QWEN4_PREFILL_CHUNK: usize = 256;

/// The fused DeltaNet kernels' head width and block size (`kDeltaLanes`).
const DELTANET_LANES: u32 = 128;

/// Device activations of the batched prefill, `[chunk, width]` each; the same
/// roles as [`Buffers`].
struct RowsBuffers {
    /// `[chunk, 4]`: each row's position in `ctrl[4 * t]`.
    ctrl: CudaSlice<i32>,
    /// `[chunk, H + E]`.
    input: CudaSlice<f32>,
    state: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    /// `[chunk, C * H]`: x' (1 + norm), the mixer GEMV's input.
    xn: CudaSlice<f32>,
    /// `[chunk, C]`: each stream's RMS inverse.
    inverse: CudaSlice<f32>,
    /// `[chunk, r + C, C]`: the mixer's per-stream partials.
    partial: CudaSlice<f32>,
    low_inject: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    branch: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    z: CudaSlice<f32>,
    /// `b` rows `[chunk, value_heads]`, then `a` rows.
    ba: CudaSlice<f32>,
    convolved: CudaSlice<f32>,
    kk: CudaSlice<f32>,
    qq: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    decay: CudaSlice<f32>,
    core: CudaSlice<f32>,
    gated: CudaSlice<f32>,
    fused_query: CudaSlice<f32>,
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    query: CudaSlice<f32>,
    attention_gate: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    /// Router logits `[chunk, experts]`, then the shared-expert gate `[chunk]`.
    router_logits: CudaSlice<f32>,
    expert_ids: CudaSlice<u32>,
    expert_weights: CudaSlice<f32>,
    /// `[chunk * (top_k + 1)]` slot ids grouped by expert.
    slot_ids: CudaSlice<u32>,
    /// `{expert, start, count}` work items, and their count.
    items: CudaSlice<u32>,
    item_count: CudaSlice<u32>,
    expert_gate_up: CudaSlice<f32>,
    expert_act: CudaSlice<f32>,
    expert_out: CudaSlice<f32>,
    ple_kv: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    ple_normed: CudaSlice<f32>,
}

/// The batched prefill: its buffers, its launch templates, and the most recent
/// instantiation.
struct Prefill {
    buffers: RowsBuffers,
    ops: Vec<RowsOp>,
    /// Tokens a chunk takes at most (the buffers' row count).
    capacity: usize,
    /// Tokens a chunk takes (at most `capacity`).
    chunk: usize,
    cached: Option<(usize, Vec<Op>)>,
    transfer: Option<StageTransfer>,
    dma: Option<AppendDma>,
}

/// QSA scratch for a number of query rows (one for decode, a chunk for the
/// batched prefill), shared by every attention layer.
struct QsaBuffers {
    staged: Option<(CudaSlice<u16>, CudaSlice<u16>)>,
    /// `[rows, (heads + 1) * head_dim]`: the `index_qk_proj` output.
    qk: CudaSlice<f32>,
    /// `[rows, heads * head_dim]`: the indexer query heads, normed and rotated.
    query: CudaSlice<f32>,
    /// `[rows, max_context / compress_ratio]`: block scores.
    scores: CudaSlice<f32>,
    /// `[rows, budget + compress_ratio - 1]`: each row's selected tokens.
    selected: CudaSlice<i32>,
}

/// One attention layer's QSA weights and state: the pooled block keys
/// `[max_context / compress_ratio, head_dim]` and the raw keys of the unfinished
/// block `[compress_ratio, head_dim]`. Neither needs a reset: a block is written
/// when its last token arrives, before any query can select it, and a tail slot
/// before the block that reads it completes.
struct QsaLayer {
    qk_proj: CudaSlice<u16>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    blocks: CudaSlice<f32>,
    tail: CudaSlice<f32>,
}

/// The `q4r_qsa_*` kernels.
#[derive(Clone, Copy)]
struct QsaKernels {
    stage: Option<sys::CUfunction>,
    query: sys::CUfunction,
    compress: sys::CUfunction,
    tail: sys::CUfunction,
    scores: sys::CUfunction,
    topk: sys::CUfunction,
    attention: sys::CUfunction,
}

/// Block threads of `q4r_qsa_scores_rows` (a warp per block key).
const QSA_SCORE_THREADS: u32 = 256;
/// Most blocks of `q4r_qsa_scores_rows` per query row (grid-stride beyond).
const QSA_SCORE_BLOCKS: usize = 64;
/// Block threads of `q4r_qsa_topk_rows`.
const QSA_TOPK_THREADS: u32 = 1024;
/// Dynamic shared memory a QSA kernel may take without an opt-in.
const QSA_SHARED_LIMIT: usize = 48 * 1024;

/// Owned device state that the ops point into. Never reallocated.
struct Buffers {
    ctrl: CudaSlice<i32>,
    /// `[H + E]`: the token's embedding row, then its gathered PLE rows.
    input: CudaSlice<f32>,
    /// The hyper-connection state `x`, `[C * H]`, and its ping-pong twin: each
    /// fused mixer reads one and writes the updated state to the other.
    state: CudaSlice<f32>,
    state_alt: CudaSlice<f32>,
    /// `[r + C, C]`: the input mixer's per-stream partial dot products.
    partial: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    /// `[r + C]`: the low-rank mix, then the inject weights.
    low_inject: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    branch: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    z: CudaSlice<f32>,
    gated: CudaSlice<f32>,
    fused_query: CudaSlice<f32>,
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    query: CudaSlice<f32>,
    attention_gate: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    expert_ids: CudaSlice<u32>,
    expert_weights: CudaSlice<f32>,
    expert_gate_up: CudaSlice<f32>,
    expert_act: CudaSlice<f32>,
    expert_out: CudaSlice<f32>,
    ple_kv: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    ple_normed: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_value: CudaSlice<f32>,
    argmax_index: CudaSlice<i32>,
    token: CudaSlice<u32>,
    inv_freq: CudaSlice<f32>,
    capture: Option<CudaSlice<f32>>,
}

/// Per-layer device weights and state the ops point into.
struct LayerState {
    _gemvs: Vec<CudaSlice<u16>>,
    _params: Vec<CudaSlice<f32>>,
    _descriptors: Vec<CudaSlice<u64>>,
    _tensors: Vec<Arc<SaltV2ResidentTensor>>,
    _q8: Vec<Arc<Qwen4Q8ResidentTensor>>,
    /// DeltaNet conv state, recurrent state; attention KV caches; PLE conv state.
    _states: Vec<CudaSlice<f32>>,
    _kv: Vec<Kv>,
}

enum Kv {
    Virtual(elastic::Range),
    Device(CudaSlice<f32>),
    Half(CudaSlice<u16>),
    Int8(CudaSlice<u16>),
    Host(MappedKv),
}

struct MappedKv {
    stream: Arc<CudaStream>,
    _allocation: PinnedHostSlice<u16>,
    ptr: sys::CUdeviceptr,
}

impl Drop for MappedKv {
    fn drop(&mut self) {
        // The raw graph pointers bypass cudarc's event tracking.
        let _ = self.stream.synchronize();
    }
}

impl Kv {
    fn allocate(
        stream: &Arc<CudaStream>,
        n: usize,
        half: bool,
        host: bool,
        words: usize,
        reserve: Option<usize>,
    ) -> Result<Self, BackendError> {
        let packed = words != 32;
        let n = if packed { n / 32 * words } else { n };
        if let Some(capacity) = reserve {
            let bytes = n
                .checked_mul(if half { 2 } else { 4 })
                .ok_or_else(|| invalid("KV byte overflow"))?;
            return elastic::Range::reserve(stream, bytes, capacity).map(Self::Virtual);
        }
        if host {
            // SAFETY: n is the checked context times KV width. The executor
            // writes each KV row before reading it. Feedback initializes
            // the complete mapping before exposing a CPU slice.
            #[allow(unsafe_code)]
            let mut allocation = unsafe {
                stream
                    .context()
                    .alloc_pinned_with_flags::<u16>(n, sys::CU_MEMHOSTALLOC_DEVICEMAP)
            }
            .map_err(|e| driver_err("pin QSA KV", &e))?;
            let cpu = allocation
                .as_mut_ptr()
                .map_err(|e| driver_err("map QSA allocation", &e))?;
            let mut ptr = 0;
            // SAFETY: allocation was made in this context with DEVICEMAP,
            // and remains owned until after stream synchronization.
            #[allow(unsafe_code)]
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut ptr, cpu.cast(), 0).result() }
                .map_err(|e| driver_err("map QSA KV", &e))?;
            Ok(Self::Host(MappedKv {
                stream: Arc::clone(stream),
                _allocation: allocation,
                ptr,
            }))
        } else if half {
            stream
                .alloc_zeros::<u16>(n)
                .map(|v| if packed { Self::Int8(v) } else { Self::Half(v) })
                .map_err(|e| alloc_or_backend("allocate half QSA KV", &e, n * 2))
        } else {
            stream
                .alloc_zeros::<f32>(n)
                .map(Self::Device)
                .map_err(|e| alloc_or_backend("allocate QSA KV", &e, n * 4))
        }
    }
    fn ptr(&self, stream: &CudaStream) -> sys::CUdeviceptr {
        match self {
            Self::Device(x) => dptr(x, stream),
            Self::Half(x) | Self::Int8(x) => dptr(x, stream),
            Self::Host(x) => x.ptr,
            Self::Virtual(x) => x.base,
        }
    }
}

const ARGMAX_BLOCKS: u32 = 128;
const ARGMAX_THREADS: u32 = 1024;
const ELEMENTWISE_THREADS: u32 = 256;

fn invalid(message: impl Into<String>) -> BackendError {
    BackendError::InvalidInput(message.into())
}

fn to_i32(value: usize, name: &str) -> Result<i32, BackendError> {
    i32::try_from(value).map_err(|_| invalid(format!("{name} exceeds the i32 kernel ABI")))
}

fn to_u32(value: usize, name: &str) -> Result<u32, BackendError> {
    u32::try_from(value).map_err(|_| invalid(format!("{name} exceeds the u32 kernel ABI")))
}

fn blocks(n: usize, threads: u32) -> Result<u32, BackendError> {
    Ok(to_u32(n, "launch size")?.div_ceil(threads).max(1))
}

// The device fast path derives per-row scale offsets from the geometry.
// A mean of two planes is not proof that each tile has two.
fn uniform_b3(t: &SaltV2ResidentTensor) -> bool {
    let tiles = t.tile_count;
    if tiles == 0 || tiles != t.rows * (t.columns / 256) || !t.plane_count.is_multiple_of(tiles) {
        return false;
    }
    let planes = t.plane_count / tiles;
    if !(1..=3).contains(&planes) || t.allocation_map_bytes as usize != tiles / 4 {
        return false;
    }
    let repeated = (planes - 1) as u8 * 0x55;
    let mask = (1u32 << (tiles % 4 * 2)) - 1;
    t.index_metadata_host
        .get(..tiles / 4)
        .is_some_and(|map| map.iter().all(|b| *b == repeated))
        && t.terminal_map_value == u32::from(repeated) & mask
}

/// The kernels the plan launches, held so their modules stay loaded.
struct Kernels {
    _module: Arc<CudaModule>,
    oxide: Arc<CudaModule>,
    functions: Vec<CudaFunction>,
}

impl Kernels {
    fn raw(&mut self, function: CudaFunction) -> sys::CUfunction {
        let raw = function.cu_function();
        self.functions.push(function);
        raw
    }
}

/// A Qwen4-MoE decoder resident on one CUDA device.
///
/// Built by [`CudaBackend::build_qwen4_resident`]. Holds its own KV cache and
/// recurrent state; [`Self::reset`] starts a new sequence.
pub struct Qwen4Resident {
    #[cfg(feature = "qsa-half")]
    feedback: Option<feedback::Feedback>,
    backed_until: usize,
    reclaim: bool,
    // Dropped before the target allocations referenced by the draft graphs.
    draft: Option<mtp::Draft>,
    draft_profile: bool,
    stream: Arc<CudaStream>,
    _kernels: Kernels,
    _layers: Vec<LayerState>,
    _final: Vec<CudaSlice<u16>>,
    _final_params: Vec<CudaSlice<f32>>,
    _ple: Vec<CudaSlice<u16>>,
    _ple_params: Vec<CudaSlice<f32>>,
    /// Rotated-input scratch (decode, then prefill), when a layer is rotated.
    _rotation: Vec<RotationScratch>,
    /// QSA scratch (decode, then the batched prefill's), when built with QSA.
    _qsa: Vec<QsaBuffers>,
    qsa_shape: Option<(usize, usize, usize)>,
    buffers: Buffers,
    /// Every state buffer `reset` zeroes.
    resettable: Vec<(sys::CUdeviceptr, usize)>,
    body: Vec<Op>,
    head: Vec<Op>,
    screen: Option<screen::Screen>,
    /// The batched prefill; `None` when the model needs token-by-token prefill.
    prefill: Option<Prefill>,
    // Optional short verification graphs; ordinary decode never allocates
    // the rollback image or per-row logits.
    verification: Option<verify::Verification>,
    /// Low-rank correction kernels' scratch and tensors.
    _lowrank: LowRank,
    body_graph: Option<SendGraph>,
    head_graph: Option<SendGraph>,
    use_graph: bool,
    hidden: usize,
    hc_count: usize,
    vocab: usize,
    layers: usize,
    ple_dim: usize,
    max_context: usize,
    position: usize,
}

impl core::fmt::Debug for Qwen4Resident {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Qwen4Resident")
            .field("layers", &self.layers)
            .field("hidden", &self.hidden)
            .field("vocab", &self.vocab)
            .field("position", &self.position)
            .field("max_context", &self.max_context)
            .field("ops", &(self.body.len() + self.head.len()))
            .finish_non_exhaustive()
    }
}

/// Plan builder state.
struct Planner<'b> {
    stream: &'b Arc<CudaStream>,
    ops: Vec<Op>,
}

impl Planner<'_> {
    fn launch(
        &mut self,
        function: sys::CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: Vec<Arg>,
        phase: Qwen4ResidentPhase,
    ) {
        self.ops.push(Op::Launch {
            function,
            grid,
            block,
            shared,
            args,
            phase,
        });
    }

    fn ptr<T>(&self, buffer: &CudaSlice<T>) -> Arg {
        Arg::Ptr(dptr(buffer, self.stream))
    }
}

impl CudaBackend {
    /// Build a device-resident Qwen4-MoE decoder.
    ///
    /// Every ternary projection must be a row-stream-servable resident SALT V2 B3
    /// tensor of this backend's context; every bf16 width must be a multiple of
    /// 256.
    ///
    /// # Errors
    /// Rejects inconsistent geometry, a tensor the executor cannot run, a context
    /// above [`QWEN4_RESIDENT_MAX_CONTEXT`], or a device allocation failure.
    pub fn build_qwen4_resident(
        &self,
        spec: &Qwen4ResidentSpec<'_>,
    ) -> Result<Qwen4Resident, BackendError> {
        self.build_qwen4_resident_with(spec, &Qwen4ResidentOptions::default())
    }

    /// Build a device-resident Qwen4-MoE decoder whose attention layers run QSA
    /// (indexed attention): each query attends to the tokens its layer's indexer
    /// selects, so the context may exceed the indexer budget. Queries whose
    /// complete blocks all fit the budget select every earlier token and run the
    /// dense attention arithmetic of [`Self::build_qwen4_resident`].
    ///
    /// # Errors
    /// As [`Self::build_qwen4_resident`], with the context bounded by
    /// [`QWEN4_RESIDENT_QSA_MAX_CONTEXT`] instead, and rejecting an indexer
    /// geometry the kernels cannot run or indexers that do not sit on exactly the
    /// attention layers.
    pub fn build_qwen4_resident_qsa(
        &self,
        spec: &Qwen4ResidentSpec<'_>,
        qsa: &Qwen4ResidentQsaSpec<'_>,
    ) -> Result<Qwen4Resident, BackendError> {
        self.build_qwen4_resident_with(
            spec,
            &Qwen4ResidentOptions {
                qsa: Some(qsa),
                ..Qwen4ResidentOptions::default()
            },
        )
    }

    /// [`Self::build_qwen4_resident`] for a checkpoint with online input
    /// rotations (`hadamard-rotation`): `rotations` is empty or holds one entry
    /// per layer. A rotated site's ternary projections read `R x`, computed
    /// into scratch just before them; Q8_0 projections and every other reader
    /// of the site's input keep reading `x`.
    ///
    /// # Errors
    /// As [`Self::build_qwen4_resident`], or a rotation whose width is not its
    /// site's input width.
    pub fn build_qwen4_resident_rotated(
        &self,
        spec: &Qwen4ResidentSpec<'_>,
        rotations: &[Qwen4ResidentLayerRotation],
    ) -> Result<Qwen4Resident, BackendError> {
        self.build_qwen4_resident_with(
            spec,
            &Qwen4ResidentOptions {
                rotations,
                ..Qwen4ResidentOptions::default()
            },
        )
    }

    /// Build a device-resident Qwen4-MoE decoder with `options`: the one
    /// builder behind [`Self::build_qwen4_resident`],
    /// [`Self::build_qwen4_resident_qsa`] and
    /// [`Self::build_qwen4_resident_rotated`], for any combination of the
    /// options (QSA, online input rotations; low-rank corrections and expert
    /// extra planes come with the spec's tensors).
    ///
    /// # Errors
    /// As the builders of the options it is given.
    #[allow(clippy::too_many_lines)]
    pub fn build_qwen4_resident_with(
        &self,
        spec: &Qwen4ResidentSpec<'_>,
        options: &Qwen4ResidentOptions<'_, '_>,
    ) -> Result<Qwen4Resident, BackendError> {
        let qsa = options.qsa;
        let rotate_v = std::env::var("TRITIUM_QWEN4_KV").as_deref() == Ok("k8v4r");
        let mixed_kv = rotate_v || std::env::var("TRITIUM_QWEN4_KV").as_deref() == Ok("k8v4");
        let packed = match std::env::var("TRITIUM_QWEN4_KV") {
            Err(std::env::VarError::NotPresent) => false,
            Ok(v)
                if matches!(v.as_str(), "int8" | "k8v4" | "k8v4r")
                    && qsa.is_none()
                    && spec.max_context <= 2048 =>
            {
                false
            }
            Ok(v)
                if matches!(v.as_str(), "int8" | "k8v4" | "k8v4r")
                    && qsa.is_some()
                    && cfg!(feature = "qsa-half")
                    && spec.attention_head_dim.is_multiple_of(32)
                    && spec.attention_kv_heads < 1 << 28
                    && spec
                        .attention_kv_heads
                        .checked_mul(spec.attention_head_dim)
                        .is_some_and(|n| n < 1 << 30) =>
            {
                true
            }
            _ => {
                return Err(invalid(
                    "INT8 KV requires qsa-half and warp aligned QSA heads",
                ));
            }
        };
        let mixed_kv = mixed_kv && packed;
        let rotate_v = rotate_v && packed;
        let half_kv =
            packed || cfg!(feature = "qsa-half") && qsa.is_some() && spec.max_context > 32768;
        let host_kv = half_kv && spec.max_context > 131072;
        let reserve = (!host_kv
            && qsa.is_some()
            && std::env::var("TRITIUM_QWEN4_ELASTIC").as_deref() == Ok("1"))
        .then_some(spec.max_context);
        let kw = if packed { 17 } else { 32 };
        let vw = if mixed_kv { 9 } else { kw };
        let rotations = options.rotations;
        let h = spec.hidden;
        let c = spec.hc_count;
        let r = spec.lowrank;
        let ch = c * h;
        let experts = spec.experts;
        let top_k = spec.top_k;
        let inter = spec.expert_intermediate;
        let key_width = spec.deltanet_key_heads * spec.deltanet_key_head_dim;
        let value_heads = spec.deltanet_value_heads;
        let value_width = value_heads * spec.deltanet_value_head_dim;
        let conv_width = 2 * key_width + value_width;
        let query_width = spec.attention_heads * spec.attention_head_dim;
        let kv_width = spec.attention_kv_heads * spec.attention_head_dim;
        let ple_dim = spec.ple.as_ref().map_or(0, |ple| ple.embed_dim);
        let context_limit = if qsa.is_some() {
            QWEN4_RESIDENT_QSA_MAX_CONTEXT
        } else {
            QWEN4_RESIDENT_MAX_CONTEXT
        };
        if spec.max_context == 0 || spec.max_context > context_limit {
            return Err(invalid(format!(
                "resident Qwen4 context {} must be in 1..={context_limit}",
                spec.max_context
            )));
        }
        if h == 0
            || !h.is_multiple_of(256)
            || h > 256 * 8
            || c < 2
            || r == 0
            || !r.is_multiple_of(256)
            || spec.vocab == 0
            || spec.layers.is_empty()
            || experts == 0
            || top_k == 0
            || top_k > 32
            || experts > 512
            || top_k > experts
            || inter == 0
            || spec.deltanet_key_heads == 0
            || !value_heads.is_multiple_of(spec.deltanet_key_heads)
            // The fused DeltaNet kernels hold one 128-wide state column per thread.
            || spec.deltanet_key_head_dim != DELTANET_LANES as usize
            || spec.deltanet_value_head_dim != DELTANET_LANES as usize
            || spec.deltanet_conv_kernel < 2
            || spec.attention_kv_heads == 0
            || !spec.attention_heads.is_multiple_of(spec.attention_kv_heads)
            || spec.attention_head_dim > 1024
            || !spec.attention_rotary_dim.is_multiple_of(2)
            || spec.attention_rotary_dim > spec.attention_head_dim
        {
            return Err(invalid("resident Qwen4 geometry is inconsistent"));
        }
        if let Some(ple) = &spec.ple
            && (ple.layer >= spec.layers.len()
                || ple.embed_dim == 0
                || !ple.embed_dim.is_multiple_of(256)
                || ple.kernel == 0
                || ple.dilation == 0)
        {
            return Err(invalid("resident Qwen4 PLE geometry is inconsistent"));
        }
        if !rotations.is_empty() && rotations.len() != spec.layers.len() {
            return Err(invalid(format!(
                "resident Qwen4 has {} layer rotations for {} layers",
                rotations.len(),
                spec.layers.len()
            )));
        }
        for (index, (rotation, layer)) in rotations.iter().zip(&spec.layers).enumerate() {
            let out_width = match layer.mixer {
                Qwen4ResidentMixerSpec::DeltaNet { .. } => value_width,
                Qwen4ResidentMixerSpec::Attention { .. } => query_width,
            };
            for (site, site_rotation, width) in [
                ("mixer input", &rotation.mixer_in, h),
                ("mixer output", &rotation.mixer_out, out_width),
                ("expert input", &rotation.experts_in, h),
                ("expert down", &rotation.experts_down, inter),
            ] {
                if let Some(site_rotation) = site_rotation
                    && site_rotation.width() != width
                {
                    return Err(invalid(format!(
                        "resident Qwen4 layer {index} {site} rotation is {} wide, expected {width}",
                        site_rotation.width()
                    )));
                }
            }
        }
        let rotated = rotations.iter().any(|rotation| !rotation.is_identity());
        if let Some(qsa) = qsa
            && (qsa.heads == 0
                || qsa.head_dim == 0
                || !qsa.head_dim.is_multiple_of(32)
                || qsa.head_dim > 1024
                || qsa.head_dim < spec.attention_rotary_dim
                || qsa.compress_ratio == 0
                || qsa.budget == 0
                || !qsa.budget.is_multiple_of(qsa.compress_ratio)
                || qsa.heads * qsa.head_dim * 4 > QSA_SHARED_LIMIT
                || qsa.max_selected() * 4 > QSA_SHARED_LIMIT
                || qsa.indexers.len() != spec.layers.len()
                || qsa
                    .indexers
                    .iter()
                    .zip(&spec.layers)
                    .any(|(indexer, layer)| {
                        indexer.is_some()
                            != matches!(layer.mixer, Qwen4ResidentMixerSpec::Attention { .. })
                    }))
        {
            return Err(invalid(
                "resident Qwen4 QSA geometry is inconsistent (or its indexers do not sit on \
                 exactly the attention layers)",
            ));
        }

        let stream = &self.stream;
        let zeros = |len: usize, name: &str| {
            stream
                .alloc_zeros::<f32>(len.max(1))
                .map_err(|error| alloc_or_backend(name, &error, len * 4))
        };
        let upload_f32 = |values: &[f32], expected: usize, name: &str| {
            if values.len() != expected {
                return Err(invalid(format!(
                    "resident Qwen4 {name} has {} values, expected {expected}",
                    values.len()
                )));
            }
            stream
                .clone_htod(values)
                .map_err(|error| alloc_or_backend(name, &error, expected * 4))
        };
        let upload_bf16 = |parts: &[(&[u16], usize)], name: &str| {
            let total: usize = parts.iter().map(|(_, len)| len).sum();
            let mut joined = Vec::with_capacity(total);
            for (values, expected) in parts {
                if values.len() != *expected {
                    return Err(invalid(format!(
                        "resident Qwen4 {name} has {} values, expected {expected}",
                        values.len()
                    )));
                }
                joined.extend_from_slice(values);
            }
            stream
                .clone_htod(&joined)
                .map_err(|error| alloc_or_backend(name, &error, total * 2))
        };
        let check = |tensor: &SaltV2ResidentTensor, rows: usize, columns: usize, name: &str| {
            self.validate_salt_v2_resident_context(tensor)?;
            if tensor.rows != rows || tensor.columns != columns {
                return Err(invalid(format!(
                    "resident Qwen4 {name} is {}x{}, expected {rows}x{columns}",
                    tensor.rows, tensor.columns
                )));
            }
            salt_v2_stream_dispatch(tensor.columns, tensor.scale_group_size, tensor.codec_tag)
                .ok_or_else(|| {
                    invalid(format!(
                        "resident Qwen4 {name} is not a shape the row-stream GEMV serves"
                    ))
                })
        };

        let check_q8 = |tensor: &Qwen4Q8ResidentTensor, rows: usize, columns: usize, name: &str| {
            if !self.same_context(&tensor.codes) || !self.same_context(&tensor.scales) {
                return Err(invalid(format!(
                    "resident Qwen4 {name} belongs to a different CUDA context"
                )));
            }
            if tensor.rows != rows || tensor.columns != columns {
                return Err(invalid(format!(
                    "resident Qwen4 {name} is {}x{}, expected {rows}x{columns}",
                    tensor.rows, tensor.columns
                )));
            }
            Ok(())
        };
        let check_linear = |linear: &Qwen4ResidentLinear,
                            rows: usize,
                            columns: usize,
                            name: &str| match linear {
            Qwen4ResidentLinear::Ternary(tensor) => check(tensor, rows, columns, name).map(|_| ()),
            Qwen4ResidentLinear::Q8(tensor) => check_q8(tensor, rows, columns, name),
        };

        // Kernels.
        let module = stream
            .context()
            .load_module(Ptx::from_src(QWEN4_RESIDENT_PTX))
            .map_err(|error| driver_err("load qwen4_resident ptx", &error))?;
        let oxide = {
            let cc = stream
                .context()
                .compute_capability()
                .map_err(|e| driver_err("query Qwen4 capability", &e))?;
            if cc < crate::cuda::image_floor() {
                return Err(invalid("incompatible Qwen4 Oxide image"));
            }
            stream
                .context()
                .load_module(Ptx::from_src(include_str!(concat!(
                    env!("OUT_DIR"),
                    "/qwen4_oxide.ptx"
                ))))
                .map_err(|e| driver_err("load Qwen4 Oxide", &e))?
        };
        let mut kernels = Kernels {
            oxide: Arc::clone(&oxide),
            _module: Arc::clone(&module),
            functions: Vec::new(),
        };
        // The HC up and ordinary Q8 kernels derive row from blockDim.
        // Keep HC down fixed: its RMS reduction depends on 256 threads.
        let warp_count = |key: &str| -> Result<u32, BackendError> {
            match std::env::var(key).as_deref() {
                Ok("2") => Ok(2),
                Ok("4") => Ok(4),
                Ok("8") | Err(std::env::VarError::NotPresent) => Ok(8),
                Ok("16") => Ok(16),
                _ => Err(invalid(format!("{key} expects 2, 4, 8 or 16 warps"))),
            }
        };
        let hc_warps = warp_count("TRITIUM_QWEN4_HC_WARPS")?;
        let delta_warps = warp_count("TRITIUM_QWEN4_DELTA_WARPS")?;
        let hc_pair = cfg!(feature = "qsa-half")
            && h == 2048
            && c == 4
            && r == 256
            && std::env::var("TRITIUM_QWEN4_HC_PAIR").as_deref() == Ok("1");
        let fused = cfg!(feature = "qsa-half")
            && h == 2048
            && std::env::var("TRITIUM_QWEN4_FUSE_DELTA").as_deref() == Ok("1");
        let stage = cfg!(feature = "qsa-half")
            && h == 2048
            && inter == 512
            && std::env::var("TRITIUM_QWEN4_STAGE_P2").as_deref() == Ok("1");
        let delta_pair = cfg!(feature = "qsa-half")
            && std::env::var("TRITIUM_QWEN4_DELTA_PAIR").as_deref() == Ok("1");
        let expert_warps = if stage {
            warp_count("TRITIUM_QWEN4_P2_WARPS")?
        } else {
            SALT_V2_STREAM_WARPS
        };
        let hc_four = cfg!(feature = "qsa-half")
            && h == 2048
            && c == 4
            && r == 256
            && std::env::var("TRITIUM_QWEN4_HC_FOUR").as_deref() == Ok("1");
        let tile = half_kv && std::env::var("TRITIUM_QWEN4_QSA_TILE").as_deref() == Ok("4");
        let fuse_shared = cfg!(feature = "qsa-half")
            && inter == 512
            && std::env::var("TRITIUM_QWEN4_FUSE_SHARED").as_deref() == Ok("1");
        #[cfg(feature = "qsa-half")]
        let half_module =
            if half_kv || fuse_shared || hc_four || hc_pair || delta_pair || fused || stage {
                Some(
                    stream
                        .context()
                        .load_module(Ptx::from_src(include_str!(concat!(
                            env!("OUT_DIR"),
                            "/qsa_half.ptx"
                        ))))
                        .map_err(|e| driver_err("load QSA FP16 module", &e))?,
                )
            } else {
                None
            };
        let resolve = |module: &Arc<CudaModule>, name: &str| {
            #[cfg(feature = "qsa-half")]
            if let Some(half) = &half_module
                && (matches!(
                    name,
                    "shared_down_mix"
                        | "hc_four"
                        | "hc_pair"
                        | "delta_pair"
                        | "delta_qkv_z"
                        | "p2_stage"
                ) || (half_kv
                    && matches!(
                        name,
                        "q35_attn_prep"
                            | "q35_attn_prep_rows"
                            | "q4r_qsa_attention_rows"
                            | "q4r_qsa_stage"
                    )))
            {
                return half
                    .load_function(name)
                    .map_err(|e| driver_err("resolve half KV kernel", &e));
            }
            let module = if name.starts_with("q4r_lowrank_") || name.starts_with("q4r_qsa_") {
                module
            } else {
                &oxide
            };
            module
                .load_function(name)
                .map_err(|error| driver_err("resolve resident Qwen4 kernel", &error))
        };
        let k_init = kernels.raw(resolve(&module, "q4r_init_streams")?);
        let k_inject = kernels.raw(resolve(&module, "q4r_inject")?);
        let k_hc_down = kernels.raw(resolve(
            &module,
            if hc_pair { "hc_pair" } else { "q4r_hc_down" },
        )?);
        let k_hc_up = kernels.raw(resolve(
            &module,
            if hc_four { "hc_four" } else { "q4r_hc_up" },
        )?);
        let k_gemv_warp = kernels.raw(resolve(&module, "q4r_gemv_bf16_warp")?);
        let k_fused = if fuse_shared {
            Some(kernels.raw(resolve(&module, "shared_down_mix")?))
        } else {
            None
        };
        let k_moe_combine = kernels.raw(resolve(&module, "q4r_moe_combine")?);
        let k_ple_gate = kernels.raw(resolve(&module, "q4r_ple_gate")?);
        let k_ple_conv = kernels.raw(resolve(&module, "q4r_ple_conv")?);
        let k_init_rows = kernels.raw(resolve(&module, "q4r_init_streams_rows")?);
        let k_inject_rows = kernels.raw(resolve(&module, "q4r_inject_rows")?);
        let k_hc_prep_rows = kernels.raw(resolve(&module, "q4r_hc_prep_rows")?);
        let k_hc_dots_rows = kernels.raw(resolve(&module, "q4r_hc_dots_rows")?);
        let k_hc_combine_rows = kernels.raw(resolve(&module, "q4r_hc_combine_rows")?);
        let k_gemv_warp_rows = kernels.raw(resolve(&module, "q4r_gemv_bf16_warp_rows")?);
        let k_up_combine_rows = kernels.raw(resolve(&module, "q4r_hc_up_combine_rows")?);
        let k_gated_norm_rows = kernels.raw(resolve(&module, "q4r_gated_rmsnorm_sigmoid_rows")?);
        let k_moe_combine_rows = kernels.raw(resolve(&module, "q4r_moe_combine_rows")?);
        let k_ple_gate_rows = kernels.raw(resolve(&module, "q4r_ple_gate_rows")?);
        let k_ple_conv_rows = kernels.raw(resolve(&module, "q4r_ple_conv_rows")?);
        let k_group_experts = kernels.raw(resolve(&module, "q4r_group_experts")?);
        let k_gemv_q8 = kernels.raw(resolve(&module, "q4r_gemv_q8_warp")?);
        let k_pair = if delta_pair {
            Some(kernels.raw(resolve(&module, "delta_pair")?))
        } else {
            None
        };
        let k_gemv_q8_rows = kernels.raw(resolve(&module, "q4r_gemv_q8_warp_rows")?);
        let q35 = &self.qwen35_decode_module;
        let k_deltanet = kernels.raw(resolve(&module, "q4r_deltanet_core")?);
        let k_attn_prep = kernels.raw(resolve(q35, "q35_attn_prep")?);
        let k_attention = kernels.raw(resolve(q35, "q35_attention")?);
        let k_sigmoid_mul = kernels.raw(resolve(q35, "q35_sigmoid_mul")?);
        let k_argmax_partial = kernels.raw(resolve(q35, "q35_argmax_partial")?);
        let k_argmax_final = kernels.raw(resolve(q35, "q35_argmax_final")?);
        let k_conv_rows = kernels.raw(resolve(&module, "q4r_deltanet_conv_rows")?);
        let k_prep_rows = kernels.raw(resolve(&module, "q4r_deltanet_prep_rows")?);
        let k_attn_prep_rows = kernels.raw(resolve(q35, "q35_attn_prep_rows")?);
        let k_attention_rows = kernels.raw(resolve(q35, "q35_attention_rows")?);
        let k_fwht = kernels.raw(resolve(q35, "q35_signed_fwht_rows")?);
        let moe = &self.qwen4_moe_module;
        let k_router = kernels.raw(resolve(moe, "q4_router_topk")?);
        let k_swiglu = kernels.raw(resolve(moe, "q4_expert_swiglu")?);
        let k_stream_multi = kernels.raw(self.func_salt_v2_stream_multi.clone());
        let k_fused_delta = if fused {
            Some(kernels.raw(resolve(&module, "delta_qkv_z")?))
        } else {
            None
        };
        let k_stage = if stage {
            Some(kernels.raw(resolve(&module, "p2_stage")?))
        } else {
            None
        };
        let k_experts = kernels.raw(self.func_salt_v2_stream_experts.clone());
        let k_stream_rows = kernels.raw(self.func_salt_v2_stream_rows.clone());
        let k_experts_rows = kernels.raw(self.func_salt_v2_stream_rows_experts.clone());
        let k_recurrent_rows = kernels.raw(resolve(&oxide, "qwen35_deltanet_recurrent_rows128")?);
        let uniform_kernels = [
            kernels.raw(resolve(&oxide, KERNEL_NAME_SALT_V2_STREAM_MULTI)?),
            kernels.raw(resolve(&oxide, KERNEL_NAME_SALT_V2_STREAM_ROWS)?),
            kernels.raw(resolve(&oxide, KERNEL_NAME_SALT_V2_STREAM_EXPERTS)?),
            kernels.raw(resolve(&oxide, KERNEL_NAME_SALT_V2_STREAM_ROWS_EXPERTS)?),
        ];
        let k_lowrank_down = kernels.raw(resolve(&module, lowrank::LOWRANK_DOWN_KERNEL)?);
        let k_lowrank_up = kernels.raw(resolve(&module, lowrank::LOWRANK_UP_KERNEL)?);
        let qsa_kernels = match qsa {
            Some(_) => Some(QsaKernels {
                stage: if host_kv {
                    Some(kernels.raw(resolve(&module, "q4r_qsa_stage")?))
                } else {
                    None
                },
                query: kernels.raw(resolve(&module, "q4r_qsa_query_rows")?),
                compress: kernels.raw(resolve(&module, "q4r_qsa_compress_rows")?),
                tail: kernels.raw(resolve(&module, "q4r_qsa_tail_rows")?),
                scores: kernels.raw(resolve(&module, "q4r_qsa_scores_rows")?),
                topk: kernels.raw(resolve(&module, "q4r_qsa_topk_rows")?),
                attention: kernels.raw(resolve(&module, "q4r_qsa_attention_rows")?),
            }),
            None => None,
        };

        // Activations.
        let slots = top_k + 1;
        let buffers = Buffers {
            ctrl: stream
                .alloc_zeros::<i32>(4)
                .map_err(|error| alloc_or_backend("allocate Qwen4 ctrl", &error, 16))?,
            input: zeros(h + ple_dim, "allocate Qwen4 input")?,
            state: zeros(ch, "allocate Qwen4 state")?,
            state_alt: zeros(ch, "allocate Qwen4 state")?,
            partial: zeros((r + c) * c, "allocate Qwen4 mixer partials")?,
            normed: zeros(ch, "allocate Qwen4 normed")?,
            low_inject: zeros(r + c, "allocate Qwen4 low-rank mix")?,
            mixed: zeros(h, "allocate Qwen4 sublayer input")?,
            branch: zeros(h, "allocate Qwen4 sublayer output")?,
            qkv: zeros(conv_width, "allocate Qwen4 qkv")?,
            z: zeros(value_width, "allocate Qwen4 z")?,
            gated: zeros(value_width, "allocate Qwen4 gated")?,
            fused_query: zeros(2 * query_width, "allocate Qwen4 fused query")?,
            key: zeros(kv_width, "allocate Qwen4 key")?,
            value: zeros(kv_width, "allocate Qwen4 value")?,
            query: zeros(query_width, "allocate Qwen4 query")?,
            attention_gate: zeros(query_width, "allocate Qwen4 attention gate")?,
            attended: zeros(query_width, "allocate Qwen4 attended")?,
            router_logits: zeros(experts + 1, "allocate Qwen4 router logits")?,
            expert_ids: {
                // Slots 0..top_k come from the router each step; the last slot is
                // the shared expert, stacked as expert `experts`, fixed for life.
                let mut ids = vec![0u32; slots];
                ids[top_k] = to_u32(experts, "experts")?;
                stream.clone_htod(&ids).map_err(|error| {
                    alloc_or_backend("allocate Qwen4 expert ids", &error, 4 * slots)
                })?
            },
            expert_weights: zeros(top_k, "allocate Qwen4 expert weights")?,
            expert_gate_up: zeros(slots * 2 * inter, "allocate Qwen4 expert gate_up")?,
            expert_act: zeros(slots * inter, "allocate Qwen4 expert activations")?,
            expert_out: zeros(slots * h, "allocate Qwen4 expert outputs")?,
            ple_kv: zeros(ch + h, "allocate Qwen4 PLE key|value")?,
            ple_gated: zeros(ch, "allocate Qwen4 PLE gated")?,
            ple_normed: zeros(ch, "allocate Qwen4 PLE normed")?,
            logits: zeros(spec.vocab, "allocate Qwen4 logits")?,
            argmax_value: zeros(ARGMAX_BLOCKS as usize, "allocate Qwen4 argmax")?,
            argmax_index: stream
                .alloc_zeros::<i32>(ARGMAX_BLOCKS as usize)
                .map_err(|error| alloc_or_backend("allocate Qwen4 argmax", &error, 512))?,
            token: stream
                .alloc_zeros::<u32>(1)
                .map_err(|error| alloc_or_backend("allocate Qwen4 token", &error, 4))?,
            inv_freq: {
                let half = spec.attention_rotary_dim / 2;
                let inv_freq: Vec<f32> = (0..half.max(1))
                    .map(|lane| {
                        1.0 / spec
                            .rope_theta
                            .powf((2 * lane) as f32 / spec.attention_rotary_dim.max(1) as f32)
                    })
                    .collect();
                stream
                    .clone_htod(&inv_freq)
                    .map_err(|error| driver_err("upload Qwen4 RoPE frequencies", &error))?
            },
            capture: if spec.capture_layers {
                Some(zeros(
                    spec.layers.len() * ch,
                    "allocate Qwen4 layer capture",
                )?)
            } else {
                None
            },
        };

        // The capture plan (a parity aid) keeps token-by-token prefill.
        let batched = !spec.capture_layers && experts < 1024;
        let chunk = if host_kv { 64 } else { QWEN4_PREFILL_CHUNK }.min(spec.max_context);
        // The grouping kernel and both row consumers share this limit.
        // Size the queue and its launch bound from the same value.
        let group_cap = match std::env::var("TRITIUM_QWEN4_EXPERT_GROUP").as_deref() {
            Ok("auto") => 0,
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("4") => 4,
            Ok("8") | Err(std::env::VarError::NotPresent) => SALT_V2_STREAM_ROWS_MAX,
            _ => return Err(invalid("Qwen4 expert group must be auto, 1, 2, 4 or 8")),
        };
        // Bound group span by expected occupancy, leaving room for skew.
        let group_for = move |m: usize| {
            if group_cap == 0 {
                (2 * (m * top_k).div_ceil(experts))
                    .next_power_of_two()
                    .min(SALT_V2_STREAM_ROWS_MAX as usize) as u32
            } else {
                group_cap
            }
        };
        let max_items = move |m: usize| {
            let group_rows = group_for(m);
            (m * top_k).div_ceil(group_rows as usize)
                + experts.min(m * top_k)
                + m.div_ceil(group_rows as usize)
        };
        let rows_buffers = if batched {
            let n = chunk;
            Some(RowsBuffers {
                ctrl: stream.alloc_zeros::<i32>(4 * n).map_err(|error| {
                    alloc_or_backend("allocate Qwen4 prefill ctrl", &error, 16 * n)
                })?,
                input: zeros(n * (h + ple_dim), "allocate Qwen4 prefill input")?,
                state: zeros(n * ch, "allocate Qwen4 prefill state")?,
                normed: zeros(n * ch, "allocate Qwen4 prefill normed")?,
                xn: zeros(n * ch, "allocate Qwen4 prefill mixer input")?,
                inverse: zeros(n * c, "allocate Qwen4 prefill stream norms")?,
                partial: zeros(n * (r + c) * c, "allocate Qwen4 prefill mixer partials")?,
                low_inject: zeros(n * (r + c), "allocate Qwen4 prefill low-rank mix")?,
                mixed: zeros(n * h, "allocate Qwen4 prefill sublayer input")?,
                branch: zeros(n * h, "allocate Qwen4 prefill sublayer output")?,
                qkv: zeros(n * conv_width, "allocate Qwen4 prefill qkv")?,
                z: zeros(n * value_width, "allocate Qwen4 prefill z")?,
                ba: zeros(n * 2 * value_heads, "allocate Qwen4 prefill b|a")?,
                convolved: zeros(n * conv_width, "allocate Qwen4 prefill convolved")?,
                kk: zeros(n * key_width, "allocate Qwen4 prefill kk")?,
                qq: zeros(n * key_width, "allocate Qwen4 prefill qq")?,
                beta: zeros(n * value_heads, "allocate Qwen4 prefill beta")?,
                decay: zeros(n * value_heads, "allocate Qwen4 prefill decay")?,
                core: zeros(n * value_width, "allocate Qwen4 prefill core")?,
                gated: zeros(n * value_width, "allocate Qwen4 prefill gated")?,
                fused_query: zeros(n * 2 * query_width, "allocate Qwen4 prefill fused query")?,
                key: zeros(n * kv_width, "allocate Qwen4 prefill key")?,
                value: zeros(n * kv_width, "allocate Qwen4 prefill value")?,
                query: zeros(n * query_width, "allocate Qwen4 prefill query")?,
                attention_gate: zeros(n * query_width, "allocate Qwen4 prefill attention gate")?,
                attended: zeros(n * query_width, "allocate Qwen4 prefill attended")?,
                router_logits: zeros(n * (experts + 1), "allocate Qwen4 prefill router logits")?,
                expert_ids: stream.alloc_zeros::<u32>(n * top_k).map_err(|error| {
                    alloc_or_backend("allocate Qwen4 prefill expert ids", &error, 4 * n * top_k)
                })?,
                expert_weights: zeros(n * top_k, "allocate Qwen4 prefill expert weights")?,
                slot_ids: stream.alloc_zeros::<u32>(n * slots).map_err(|error| {
                    alloc_or_backend("allocate Qwen4 prefill slot ids", &error, 4 * n * slots)
                })?,
                items: stream
                    .alloc_zeros::<u32>(3 * (1..=n).map(max_items).max().unwrap_or_default())
                    .map_err(|error| {
                        alloc_or_backend("allocate Qwen4 prefill expert items", &error, 12 * n)
                    })?,
                item_count: stream.alloc_zeros::<u32>(1).map_err(|error| {
                    alloc_or_backend("allocate Qwen4 prefill expert items", &error, 4)
                })?,
                expert_gate_up: zeros(n * slots * 2 * inter, "allocate Qwen4 prefill gate_up")?,
                expert_act: zeros(n * slots * inter, "allocate Qwen4 prefill activations")?,
                expert_out: zeros(n * slots * h, "allocate Qwen4 prefill expert outputs")?,
                ple_kv: zeros(n * (ch + h), "allocate Qwen4 prefill PLE key|value")?,
                ple_gated: zeros(n * ch, "allocate Qwen4 prefill PLE gated")?,
                ple_normed: zeros(n * ch, "allocate Qwen4 prefill PLE normed")?,
            })
        } else {
            None
        };
        // Rotated-input scratch: one row for decode, a chunk for the prefill.
        let rotation_scratch = |rows: usize| -> Result<RotationScratch, BackendError> {
            Ok(RotationScratch {
                input: zeros(rows * h, "allocate Qwen4 rotated input")?,
                mixer_out: zeros(
                    rows * value_width.max(query_width),
                    "allocate Qwen4 rotated mixer output",
                )?,
                expert_act: zeros(
                    rows * slots * inter,
                    "allocate Qwen4 rotated expert activations",
                )?,
            })
        };
        let rot_buffers = if rotated {
            Some(rotation_scratch(1)?)
        } else {
            None
        };
        let rot_rows = if rotated && rows_buffers.is_some() {
            Some(rotation_scratch(chunk)?)
        } else {
            None
        };
        let upload_rotation = |rotation: Option<&Qwen4ResidentRotation>,
                               params: &mut Vec<CudaSlice<f32>>|
         -> Result<Option<DeviceRotation>, BackendError> {
            let Some(rotation) = rotation else {
                return Ok(None);
            };
            let signs = upload_f32(rotation.signs(), rotation.width(), "rotation signs")?;
            let device = DeviceRotation {
                signs: dptr(&signs, stream),
                width: rotation.width(),
                block: rotation.block(),
                scale: rotation.scale(),
            };
            params.push(signs);
            Ok(Some(device))
        };
        // QSA scratch: one query row for decode, a chunk for the batched prefill.
        let qsa_buffers = match qsa {
            Some(qsa) => {
                let max_blocks = spec.max_context / qsa.compress_ratio;
                let scratch = |rows: usize| -> Result<QsaBuffers, BackendError> {
                    let selected = rows * qsa.max_selected();
                    let staged = if host_kv {
                        let len = selected
                            .checked_mul(kv_width)
                            .ok_or_else(|| invalid("QSA staging overflow"))?;
                        let alloc = || {
                            stream
                                .alloc_zeros::<u16>(len)
                                .map_err(|e| alloc_or_backend("QSA staged KV", &e, len * 2))
                        };
                        Some((alloc()?, alloc()?))
                    } else {
                        None
                    };
                    Ok(QsaBuffers {
                        staged,
                        qk: zeros(
                            rows * (qsa.heads + 1) * qsa.head_dim,
                            "allocate Qwen4 QSA index_qk",
                        )?,
                        query: zeros(rows * qsa.heads * qsa.head_dim, "allocate Qwen4 QSA query")?,
                        scores: zeros(rows * max_blocks, "allocate Qwen4 QSA block scores")?,
                        selected: stream
                            .alloc_zeros::<i32>(selected.max(1))
                            .map_err(|error| {
                                alloc_or_backend(
                                    "allocate Qwen4 QSA selection",
                                    &error,
                                    4 * selected,
                                )
                            })?,
                    })
                };
                let decode = scratch(1)?;
                let prefill = if rows_buffers.is_some() {
                    Some(scratch(chunk)?)
                } else {
                    None
                };
                Some((decode, prefill))
            }
            None => None,
        };
        let mut rows_ops: Vec<RowsOp> = Vec::new();
        let mut replay = verify::Replay::default();
        let mut corrector = LowRank::new(
            stream,
            k_lowrank_down,
            k_lowrank_up,
            &spec.layers,
            top_k,
            rows_buffers.as_ref().map(|_| chunk),
        )?;
        let fused_inject = !spec.capture_layers;
        let eps = spec.rms_norm_eps;
        let inv_c = 1.0f32 / c as f32;
        let h_i = to_i32(h, "hidden")?;
        let c_i = to_i32(c, "hc_count")?;
        let mut planner = Planner {
            stream,
            ops: Vec::new(),
        };
        let mut resettable: Vec<(sys::CUdeviceptr, usize)> = Vec::new();

        // A dense bf16 GEMV, warp per row.
        let gemv = |planner: &mut Planner<'_>,
                    weight: &CudaSlice<u16>,
                    input: sys::CUdeviceptr,
                    output: sys::CUdeviceptr,
                    rows: usize,
                    k: usize,
                    mode: i32,
                    split: usize,
                    phase: Qwen4ResidentPhase|
         -> Result<(), BackendError> {
            if !k.is_multiple_of(256) || weight.len() != rows * k {
                return Err(invalid("resident Qwen4 bf16 GEMV shape is inconsistent"));
            }
            let args = vec![
                planner.ptr(weight),
                Arg::Ptr(input),
                Arg::Ptr(output),
                Arg::I32(to_i32(rows, "GEMV rows")?),
                Arg::I32(to_i32(k, "GEMV width")?),
                Arg::I32(mode),
                Arg::I32(to_i32(split, "GEMV split")?),
                Arg::F32(inv_c),
                Arg::I32(to_i32(rows, "GEMV rows")?),
                Arg::I32(0),
            ];
            planner.launch(
                k_gemv_warp,
                (blocks(rows, 8)?, 1, 1),
                (256, 1, 1),
                0,
                args,
                phase,
            );
            Ok(())
        };
        // A fused row-stream SALT GEMV over `members`, each writing its own output.
        let salt = |planner: &mut Planner<'_>,
                    members: &[(&SaltV2ResidentTensor, sys::CUdeviceptr)],
                    input: sys::CUdeviceptr,
                    phase: Qwen4ResidentPhase|
         -> Result<CudaSlice<u64>, BackendError> {
            let k = members
                .first()
                .map(|(tensor, _)| tensor.columns)
                .ok_or_else(|| invalid("empty fused group"))?;
            let mut words = Vec::with_capacity(members.len() * SALT_STREAM_DESCRIPTOR_WORDS);
            let mut first_row = 0u32;
            for (tensor, output) in members {
                if tensor.columns != k {
                    return Err(invalid("fused group members disagree on width"));
                }
                words.extend(salt_stream_descriptor(tensor, stream, *output, first_row)?);
                first_row = first_row
                    .checked_add(to_u32(tensor.rows, "fused rows")?)
                    .ok_or_else(|| invalid("fused rows overflow"))?;
            }
            let descriptors = stream
                .clone_htod(&words)
                .map_err(|error| driver_err("upload Qwen4 fused descriptors", &error))?;
            let table = salt_v2_stream_dispatch(k, 128, 1)
                .ok_or_else(|| invalid("fused group width is not row-stream"))?;
            let k_stream_multi = if members.iter().all(|(t, _)| uniform_b3(t)) {
                uniform_kernels[0]
            } else {
                k_stream_multi
            };
            planner.launch(
                k_stream_multi,
                (first_row.div_ceil(SALT_V2_STREAM_WARPS), 1, 1),
                (SALT_V2_STREAM_WARPS * 32, 1, 1),
                SALT_V2_B3_TABLE_BYTES + table * SALT_V2_STREAM_WARPS,
                vec![
                    Arg::Ptr(input),
                    planner.ptr(&descriptors),
                    Arg::U32(to_u32(members.len(), "fused members")?),
                    Arg::U32(first_row),
                    Arg::U32(to_u32(k, "fused width")?),
                    Arg::U32(table),
                ],
                phase,
            );
            Ok(descriptors)
        };
        // A Q8_0 GEMV, warp per row, into `output`.
        let q8 = |planner: &mut Planner<'_>,
                  tensor: &Qwen4Q8ResidentTensor,
                  input: sys::CUdeviceptr,
                  output: sys::CUdeviceptr,
                  phase: Qwen4ResidentPhase|
         -> Result<(), BackendError> {
            let pair = k_pair.filter(|_| {
                phase == Qwen4ResidentPhase::DeltaNetProjection
                    && tensor.rows.is_multiple_of(2)
                    && matches!(tensor.columns, 2048 | 4096)
                    && input.is_multiple_of(16)
            });
            let warps = if phase == Qwen4ResidentPhase::DeltaNetProjection && pair.is_none() {
                delta_warps
            } else {
                8
            };
            planner.launch(
                pair.unwrap_or(k_gemv_q8),
                (
                    blocks(tensor.rows, if pair.is_some() { 16 } else { warps })?,
                    1,
                    1,
                ),
                (warps * 32, 1, 1),
                0,
                vec![
                    planner.ptr(&tensor.codes),
                    planner.ptr(&tensor.scales),
                    Arg::Ptr(input),
                    Arg::Ptr(output),
                    Arg::I32(to_i32(tensor.rows, "Q8_0 rows")?),
                    Arg::I32(to_i32(tensor.columns, "Q8_0 width")?),
                ],
                phase,
            );
            Ok(())
        };
        // `members` on one input: the ternary ones as one fused row-stream launch
        // (its descriptors returned), each Q8_0 one as its own GEMV.
        let project = |planner: &mut Planner<'_>,
                       members: &[(&Qwen4ResidentLinear, sys::CUdeviceptr)],
                       input: sys::CUdeviceptr,
                       phase: Qwen4ResidentPhase|
         -> Result<Option<CudaSlice<u64>>, BackendError> {
            let ternary: Vec<(&SaltV2ResidentTensor, sys::CUdeviceptr)> = members
                .iter()
                .filter_map(|(linear, output)| match linear {
                    Qwen4ResidentLinear::Ternary(tensor) => Some((tensor.as_ref(), *output)),
                    Qwen4ResidentLinear::Q8(_) => None,
                })
                .collect();
            let descriptors = if ternary.is_empty() {
                None
            } else {
                Some(salt(planner, &ternary, input, phase)?)
            };
            for (linear, output) in members {
                if let Qwen4ResidentLinear::Q8(tensor) = linear {
                    q8(planner, tensor, input, *output, phase)?;
                }
            }
            Ok(descriptors)
        };
        // `R x` of `rows` rows at `input` into `scratch` (the `hadamard-rotation`
        // extension), returning what the site's ternary GEMVs read: `scratch`, or
        // `input` itself when the site is not rotated.
        let rotate = |planner: &mut Planner<'_>,
                      rotation: Option<DeviceRotation>,
                      input: sys::CUdeviceptr,
                      scratch: Option<&CudaSlice<f32>>,
                      rows: usize,
                      phase: Qwen4ResidentPhase|
         -> Result<sys::CUdeviceptr, BackendError> {
            let Some(rotation) = rotation else {
                return Ok(input);
            };
            let scratch = scratch.ok_or_else(|| invalid("rotated site without scratch"))?;
            let (slices, threads, shared) = rotation.launch_shape()?;
            let output = dptr(scratch, stream);
            planner.launch(
                k_fwht,
                (slices, to_u32(rows, "rotated rows")?, 1),
                (threads, 1, 1),
                shared,
                vec![
                    Arg::Ptr(input),
                    Arg::Ptr(output),
                    Arg::Ptr(rotation.signs),
                    Arg::I32(to_i32(rotation.width, "rotation width")?),
                    Arg::I32(to_i32(rotation.block, "rotation block")?),
                    Arg::F32(rotation.scale),
                    Arg::I32(0),
                ],
                phase,
            );
            Ok(output)
        };
        // `project` with the ternary members on `rotated` and the Q8_0 ones on
        // `input` (the same launches, in the same order, when they are equal).
        let project_split = |planner: &mut Planner<'_>,
                             members: &[(&Qwen4ResidentLinear, sys::CUdeviceptr)],
                             rotated: sys::CUdeviceptr,
                             input: sys::CUdeviceptr,
                             phase: Qwen4ResidentPhase|
         -> Result<Option<CudaSlice<u64>>, BackendError> {
            let (ternary, q8_members): (Vec<_>, Vec<_>) = members
                .iter()
                .copied()
                .partition(|(linear, _)| matches!(linear, Qwen4ResidentLinear::Ternary(_)));
            let descriptors = project(planner, &ternary, rotated, phase)?;
            project(planner, &q8_members, input, phase)?;
            Ok(descriptors)
        };
        // x += w * y in place on the state buffer at `state` (the pending update,
        // where a fused mixer cannot take it).
        let inject = |planner: &mut Planner<'_>,
                      buffers: &Buffers,
                      state: sys::CUdeviceptr|
         -> Result<(), BackendError> {
            let args = vec![
                Arg::Ptr(state),
                planner.ptr(&buffers.branch),
                Arg::Ptr(dptr(&buffers.low_inject, stream) + (r * 4) as u64),
                Arg::I32(h_i),
                Arg::I32(c_i),
            ];
            planner.launch(
                k_inject,
                (blocks(ch, ELEMENTWISE_THREADS)?, 1, 1),
                (ELEMENTWISE_THREADS, 1, 1),
                0,
                args,
                Qwen4ResidentPhase::HyperConnection,
            );
            Ok(())
        };
        // One hyper-connection mixer in two launches: the pending update, norm and
        // down|inject GEMV (`q4r_hc_down`, state_in -> state_out), then the
        // low-rank combine and up projection into `mixed` (`q4r_hc_up`).
        let hyper = |planner: &mut Planner<'_>,
                     buffers: &Buffers,
                     state_in: sys::CUdeviceptr,
                     state_out: sys::CUdeviceptr,
                     mode: i32,
                     norm: &CudaSlice<f32>,
                     down_inject: &CudaSlice<u16>,
                     up: &CudaSlice<u16>,
                     rows: usize|
         -> Result<(), BackendError> {
            if down_inject.len() != rows * ch || up.len() != ch * r {
                return Err(invalid(
                    "resident Qwen4 hyper-connection shape is inconsistent",
                ));
            }
            planner.launch(
                k_hc_down,
                (
                    blocks(rows, if hc_pair { 16 } else { 8 })?,
                    to_u32(c, "hc_count")?,
                    1,
                ),
                (256, 1, 1),
                to_u32(h * 4, "hidden")?,
                vec![
                    Arg::Ptr(state_in),
                    Arg::Ptr(state_out),
                    planner.ptr(&buffers.branch),
                    Arg::Ptr(dptr(&buffers.low_inject, stream) + (r * 4) as u64),
                    Arg::I32(mode),
                    planner.ptr(norm),
                    planner.ptr(down_inject),
                    planner.ptr(&buffers.partial),
                    planner.ptr(&buffers.normed),
                    Arg::I32(to_i32(rows, "mixer rows")?),
                    Arg::I32(h_i),
                    Arg::I32(c_i),
                    Arg::F32(eps),
                ],
                Qwen4ResidentPhase::HyperConnection,
            );
            planner.launch(
                k_hc_up,
                (blocks(h, hc_warps)?, 1, 1),
                (hc_warps * 32, 1, 1),
                to_u32(rows * 4, "mixer rows")?,
                vec![
                    planner.ptr(up),
                    planner.ptr(&buffers.partial),
                    planner.ptr(&buffers.low_inject),
                    planner.ptr(&buffers.normed),
                    planner.ptr(&buffers.mixed),
                    Arg::I32(to_i32(rows, "mixer rows")?),
                    Arg::I32(h_i),
                    Arg::I32(c_i),
                    Arg::I32(to_i32(r, "lowrank")?),
                    Arg::F32(inv_c),
                ],
                Qwen4ResidentPhase::HyperConnection,
            );
            Ok(())
        };
        let hyper_weights = |hyper: &Qwen4ResidentHyperSpec<'_>, name: &str| {
            let mut parts: Vec<(&[u16], usize)> = vec![(hyper.down, r * ch)];
            if let Some(inject) = hyper.inject {
                parts.push((inject, c * ch));
            }
            Ok::<_, BackendError>((
                upload_bf16(&parts, name)?,
                upload_bf16(&[(hyper.up, ch * r)], name)?,
                upload_f32(hyper.norm, ch, name)?,
            ))
        };

        // Batched prefill twins of the helpers above.
        let fixed = RowsArg::Fixed;
        let gemv_rows = |ops: &mut Vec<RowsOp>,
                         weight: sys::CUdeviceptr,
                         input: sys::CUdeviceptr,
                         in_stride: usize,
                         output: sys::CUdeviceptr,
                         rows: usize,
                         k: usize,
                         mode: i32,
                         split: usize,
                         out_split: usize,
                         out_second: usize,
                         phase: Qwen4ResidentPhase|
         -> Result<(), BackendError> {
            // Each output row is `gemv`'s warp arithmetic.
            let (function, per_act, per_tile) = (k_gemv_warp_rows, 8, 32);
            let tiles = to_u32(rows.div_ceil(per_tile), "GEMV row tiles")?;
            ops.push(RowsOp {
                function,
                grid: Box::new(move |m| (per_rows(m, per_act), tiles, 1)),
                block: (256, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    fixed(Arg::Ptr(weight)),
                    fixed(Arg::Ptr(input)),
                    fixed(Arg::I32(to_i32(in_stride, "GEMV input stride")?)),
                    fixed(Arg::Ptr(output)),
                    fixed(Arg::I32(to_i32(rows, "GEMV rows")?)),
                    fixed(Arg::I32(to_i32(k, "GEMV width")?)),
                    fixed(Arg::I32(mode)),
                    fixed(Arg::I32(to_i32(split, "GEMV split")?)),
                    fixed(Arg::F32(inv_c)),
                    rows_i32(1),
                    fixed(Arg::I32(to_i32(out_split, "GEMV output split")?)),
                    fixed(Arg::I32(to_i32(out_second, "GEMV output offset")?)),
                ],
                phase,
            });
            Ok(())
        };
        let salt_rows = |ops: &mut Vec<RowsOp>,
                         members: &[(&SaltV2ResidentTensor, sys::CUdeviceptr)],
                         input: sys::CUdeviceptr,
                         phase: Qwen4ResidentPhase|
         -> Result<CudaSlice<u64>, BackendError> {
            let k = members
                .first()
                .map(|(tensor, _)| tensor.columns)
                .ok_or_else(|| invalid("empty fused group"))?;
            let mut words = Vec::with_capacity(members.len() * SALT_STREAM_DESCRIPTOR_WORDS);
            let mut first_row = 0u32;
            for (tensor, output) in members {
                words.extend(salt_stream_descriptor(tensor, stream, *output, first_row)?);
                first_row = first_row
                    .checked_add(to_u32(tensor.rows, "fused rows")?)
                    .ok_or_else(|| invalid("fused rows overflow"))?;
            }
            let descriptors = stream
                .clone_htod(&words)
                .map_err(|error| driver_err("upload Qwen4 prefill descriptors", &error))?;
            let table = salt_v2_stream_dispatch(k, 128, 1)
                .ok_or_else(|| invalid("fused group width is not row-stream"))?;
            let blocks_x = first_row.div_ceil(SALT_V2_STREAM_WARPS);
            let k_stream_rows = if members.iter().all(|(t, _)| uniform_b3(t)) {
                uniform_kernels[1]
            } else {
                k_stream_rows
            };
            ops.push(RowsOp {
                function: k_stream_rows,
                grid: Box::new(move |m| {
                    (blocks_x, per_rows(m, SALT_V2_STREAM_ROWS_MAX as usize), 1)
                }),
                block: (SALT_V2_STREAM_WARPS * 32, 1, 1),
                shared: Box::new(move |_| SALT_V2_B3_TABLE_BYTES + table * SALT_V2_STREAM_WARPS),
                args: vec![
                    fixed(Arg::Ptr(input)),
                    fixed(Arg::Ptr(dptr(&descriptors, stream))),
                    fixed(Arg::U32(to_u32(members.len(), "fused members")?)),
                    fixed(Arg::U32(first_row)),
                    fixed(Arg::U32(to_u32(k, "fused width")?)),
                    fixed(Arg::U32(table)),
                    rows_u32(1),
                ],
                phase,
            });
            Ok(descriptors)
        };
        // `q8` for m rows: `output + t * out_stride` gets row t's projection of
        // `input + t * in_stride`, each output the decode kernel's arithmetic.
        let q8_rows = |ops: &mut Vec<RowsOp>,
                       tensor: &Qwen4Q8ResidentTensor,
                       input: sys::CUdeviceptr,
                       in_stride: usize,
                       output: sys::CUdeviceptr,
                       out_stride: usize,
                       phase: Qwen4ResidentPhase|
         -> Result<(), BackendError> {
            let tiles = to_u32(tensor.rows.div_ceil(32), "Q8_0 row tiles")?;
            ops.push(RowsOp {
                function: k_gemv_q8_rows,
                grid: Box::new(move |m| (per_rows(m, 8), tiles, 1)),
                block: (256, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    fixed(Arg::Ptr(dptr(&tensor.codes, stream))),
                    fixed(Arg::Ptr(dptr(&tensor.scales, stream))),
                    fixed(Arg::Ptr(input)),
                    fixed(Arg::I32(to_i32(in_stride, "Q8_0 input stride")?)),
                    fixed(Arg::Ptr(output)),
                    fixed(Arg::I32(to_i32(out_stride, "Q8_0 output stride")?)),
                    fixed(Arg::I32(to_i32(tensor.rows, "Q8_0 rows")?)),
                    fixed(Arg::I32(to_i32(tensor.columns, "Q8_0 width")?)),
                    rows_i32(1),
                ],
                phase,
            });
            Ok(())
        };
        // `project` for prompt rows (`[m, k]` input, `[m, rows]` outputs).
        let project_rows = |ops: &mut Vec<RowsOp>,
                            members: &[(&Qwen4ResidentLinear, sys::CUdeviceptr)],
                            input: sys::CUdeviceptr,
                            phase: Qwen4ResidentPhase|
         -> Result<Option<CudaSlice<u64>>, BackendError> {
            let ternary: Vec<(&SaltV2ResidentTensor, sys::CUdeviceptr)> = members
                .iter()
                .filter_map(|(linear, output)| match linear {
                    Qwen4ResidentLinear::Ternary(tensor) => Some((tensor.as_ref(), *output)),
                    Qwen4ResidentLinear::Q8(_) => None,
                })
                .collect();
            let descriptors = if ternary.is_empty() {
                None
            } else {
                Some(salt_rows(ops, &ternary, input, phase)?)
            };
            for (linear, output) in members {
                if let Qwen4ResidentLinear::Q8(tensor) = linear {
                    let (rows, k) = linear.shape();
                    q8_rows(ops, tensor, input, k, *output, rows, phase)?;
                }
            }
            Ok(descriptors)
        };
        // `rotate` for prompt rows: `rows_per_token` rows of each of the chunk's
        // tokens, each row the decode launch's arithmetic.
        let rotate_rows = |ops: &mut Vec<RowsOp>,
                           rotation: Option<DeviceRotation>,
                           input: sys::CUdeviceptr,
                           scratch: Option<&CudaSlice<f32>>,
                           rows_per_token: usize,
                           phase: Qwen4ResidentPhase|
         -> Result<sys::CUdeviceptr, BackendError> {
            let Some(rotation) = rotation else {
                return Ok(input);
            };
            let scratch = scratch.ok_or_else(|| invalid("rotated site without scratch"))?;
            let (slices, threads, shared) = rotation.launch_shape()?;
            let output = dptr(scratch, stream);
            ops.push(RowsOp {
                function: k_fwht,
                grid: Box::new(move |m| (slices, per_rows(m * rows_per_token, 1), 1)),
                block: (threads, 1, 1),
                shared: Box::new(move |_| shared),
                args: vec![
                    fixed(Arg::Ptr(input)),
                    fixed(Arg::Ptr(output)),
                    fixed(Arg::Ptr(rotation.signs)),
                    fixed(Arg::I32(to_i32(rotation.width, "rotation width")?)),
                    fixed(Arg::I32(to_i32(rotation.block, "rotation block")?)),
                    fixed(Arg::F32(rotation.scale)),
                    fixed(Arg::I32(0)),
                ],
                phase,
            });
            Ok(output)
        };
        // `project_split` for prompt rows.
        let project_rows_split = |ops: &mut Vec<RowsOp>,
                                  members: &[(&Qwen4ResidentLinear, sys::CUdeviceptr)],
                                  rotated: sys::CUdeviceptr,
                                  input: sys::CUdeviceptr,
                                  phase: Qwen4ResidentPhase|
         -> Result<Option<CudaSlice<u64>>, BackendError> {
            let (ternary, q8_members): (Vec<_>, Vec<_>) = members
                .iter()
                .copied()
                .partition(|(linear, _)| matches!(linear, Qwen4ResidentLinear::Ternary(_)));
            let descriptors = project_rows(ops, &ternary, rotated, phase)?;
            project_rows(ops, &q8_members, input, phase)?;
            Ok(descriptors)
        };
        // `hyper` for prompt rows: state update, norms and xn in place
        // (`q4r_hc_prep_rows`), the stream partials (`q4r_hc_dots_rows`), the
        // low-rank mix (`q4r_hc_combine_rows`) and the up projection, each row the
        // decode kernels' arithmetic.
        let hyper_rows = |ops: &mut Vec<RowsOp>,
                          rb: &RowsBuffers,
                          norm: &CudaSlice<f32>,
                          add: bool,
                          down_inject: &CudaSlice<u16>,
                          up: &CudaSlice<u16>,
                          rows: usize|
         -> Result<(), BackendError> {
            let streams = to_u32(c, "hc_count")?;
            ops.push(RowsOp {
                function: k_hc_prep_rows,
                grid: Box::new(move |m| (streams, per_rows(m, 1), 1)),
                block: (256, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    fixed(Arg::Ptr(dptr(&rb.state, stream))),
                    fixed(Arg::Ptr(dptr(&rb.branch, stream))),
                    fixed(Arg::Ptr(dptr(&rb.low_inject, stream) + (r * 4) as u64)),
                    fixed(Arg::I32(to_i32(r + c, "inject stride")?)),
                    fixed(Arg::I32(i32::from(add))),
                    fixed(Arg::Ptr(dptr(norm, stream))),
                    fixed(Arg::Ptr(dptr(&rb.normed, stream))),
                    fixed(Arg::Ptr(dptr(&rb.xn, stream))),
                    fixed(Arg::Ptr(dptr(&rb.inverse, stream))),
                    fixed(Arg::I32(h_i)),
                    fixed(Arg::I32(c_i)),
                    fixed(Arg::F32(eps)),
                ],
                phase: Qwen4ResidentPhase::HyperConnection,
            });
            let row_blocks = to_u32(rows.div_ceil(32), "mixer row tiles")?;
            ops.push(RowsOp {
                function: k_hc_dots_rows,
                grid: Box::new(move |m| (per_rows(m, 8), row_blocks, streams)),
                block: (256, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    fixed(Arg::Ptr(dptr(down_inject, stream))),
                    fixed(Arg::Ptr(dptr(&rb.xn, stream))),
                    fixed(Arg::Ptr(dptr(&rb.inverse, stream))),
                    fixed(Arg::Ptr(dptr(&rb.partial, stream))),
                    fixed(Arg::I32(to_i32(rows, "mixer rows")?)),
                    fixed(Arg::I32(h_i)),
                    fixed(Arg::I32(c_i)),
                    rows_i32(1),
                ],
                phase: Qwen4ResidentPhase::HyperConnection,
            });
            ops.push(RowsOp {
                function: k_hc_combine_rows,
                grid: Box::new(move |m| (per_rows(m * rows, ELEMENTWISE_THREADS as usize), 1, 1)),
                block: (ELEMENTWISE_THREADS, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    fixed(Arg::Ptr(dptr(&rb.partial, stream))),
                    fixed(Arg::Ptr(dptr(&rb.low_inject, stream))),
                    fixed(Arg::I32(to_i32(r + c, "low-rank stride")?)),
                    fixed(Arg::I32(to_i32(rows, "mixer rows")?)),
                    fixed(Arg::I32(c_i)),
                    fixed(Arg::I32(to_i32(r, "lowrank")?)),
                    fixed(Arg::F32(inv_c)),
                    rows_i32(1),
                ],
                phase: Qwen4ResidentPhase::HyperConnection,
            });
            let lane_blocks = blocks(h, 8)?;
            ops.push(RowsOp {
                function: k_up_combine_rows,
                grid: Box::new(move |m| (lane_blocks, per_rows(m, 8), 1)),
                block: (256, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    fixed(Arg::Ptr(dptr(up, stream))),
                    fixed(Arg::Ptr(dptr(&rb.low_inject, stream))),
                    fixed(Arg::I32(to_i32(r + c, "low-rank stride")?)),
                    fixed(Arg::Ptr(dptr(&rb.normed, stream))),
                    fixed(Arg::Ptr(dptr(&rb.mixed, stream))),
                    fixed(Arg::I32(h_i)),
                    fixed(Arg::I32(c_i)),
                    fixed(Arg::I32(to_i32(r, "lowrank")?)),
                    rows_i32(1),
                ],
                phase: Qwen4ResidentPhase::HyperConnection,
            });
            Ok(())
        };
        let elementwise_rows = |per_row: usize| -> RowsFn<(u32, u32, u32)> {
            Box::new(move |m| (per_rows(m * per_row, ELEMENTWISE_THREADS as usize), 1, 1))
        };
        // One QSA attention layer over a chunk of query rows (positions in
        // `ctrl[4 * t]`; decode instantiates the one-row chunk): the indexer
        // projection of the attention input, its queries, the blocks the rows
        // complete, the unfinished block's raw keys, block scores, the top-k
        // selection, then attention from `query` over the selection into
        // `attended`. Runs after the attention prep has written the rows' keys and
        // values.
        let transfer = if host_kv && std::env::var("TRITIUM_QWEN4_QSA_ASYNC").as_deref() == Ok("1")
        {
            let k = qsa_kernels.ok_or_else(|| invalid("missing QSA"))?;
            let event = || {
                stream
                    .context()
                    .new_event(None)
                    .map_err(|e| driver_err("QSA event", &e))
            };
            Some(StageTransfer {
                anchor_ready: event()?,
                rows_ready: event()?,
                stream: stream
                    .fork()
                    .map_err(|e| driver_err("QSA transfer stream", &e))?,
                stage: k.stage.ok_or_else(|| invalid("missing stage"))?,
                attention: k.attention,
            })
        } else {
            None
        };
        let anchor = transfer.is_some()
            || host_kv && std::env::var("TRITIUM_QWEN4_QSA_ANCHOR").as_deref() == Ok("1");
        let qsa_attention_ops = |layer: &QsaLayer,
                                 scratch: &QsaBuffers,
                                 ctrl: sys::CUdeviceptr,
                                 input: sys::CUdeviceptr,
                                 query: sys::CUdeviceptr,
                                 key_cache: sys::CUdeviceptr,
                                 value_cache: sys::CUdeviceptr,
                                 attended: sys::CUdeviceptr|
         -> Result<Vec<RowsOp>, BackendError> {
            let (Some(qsa), Some(kq)) = (qsa, qsa_kernels) else {
                return Err(invalid("resident Qwen4 QSA ops need a QSA build"));
            };
            let ptr = |buffer: sys::CUdeviceptr| fixed(Arg::Ptr(buffer));
            let int =
                |value: usize, name: &str| to_i32(value, name).map(|value| fixed(Arg::I32(value)));
            let d = qsa.head_dim;
            let ratio = qsa.compress_ratio;
            let fmt = if packed { -1 } else { 1 };
            let qk_width = (qsa.heads + 1) * d;
            let max_blocks = spec.max_context / ratio;
            let heads_u = to_u32(qsa.heads, "QSA heads")?;
            let lanes = to_u32(d, "QSA head dim")?;
            let lane_bytes = lanes * 4;
            let query_bytes = to_u32(qsa.heads * d * 4, "QSA query bytes")?;
            let score_blocks = to_u32(
                max_blocks
                    .div_ceil(QSA_SCORE_THREADS as usize / 32)
                    .clamp(1, QSA_SCORE_BLOCKS),
                "QSA score blocks",
            )?;
            let attention_heads = to_u32(spec.attention_heads, "heads")?;
            let attention_threads = to_u32(spec.attention_head_dim, "head dim")?;
            let selected_bytes = to_u32(qsa.max_selected() * 4, "QSA selection bytes")?;
            let mut ops = Vec::new();
            gemv_rows(
                &mut ops,
                dptr(&layer.qk_proj, stream),
                input,
                h,
                dptr(&scratch.qk, stream),
                qk_width,
                h,
                0,
                0,
                qk_width,
                0,
                Qwen4ResidentPhase::AttentionProjection,
            )?;
            ops.push(RowsOp {
                function: kq.query,
                grid: Box::new(move |m| (heads_u, per_rows(m, 1), 1)),
                block: (lanes, 1, 1),
                shared: Box::new(move |_| lane_bytes),
                args: vec![
                    ptr(dptr(&scratch.qk, stream)),
                    ptr(dptr(&layer.q_norm, stream)),
                    ptr(dptr(&buffers.inv_freq, stream)),
                    ptr(dptr(&scratch.query, stream)),
                    ptr(ctrl),
                    int(qsa.heads, "QSA heads")?,
                    int(d, "QSA head dim")?,
                    int(spec.attention_rotary_dim, "rotary dim")?,
                    fixed(Arg::F32(eps)),
                ],
                phase: Qwen4ResidentPhase::AttentionCore,
            });
            ops.push(RowsOp {
                function: kq.compress,
                grid: Box::new(move |m| (per_rows(m, 1), 1, 1)),
                block: (lanes, 1, 1),
                shared: Box::new(move |_| lane_bytes),
                args: vec![
                    ptr(dptr(&scratch.qk, stream)),
                    ptr(dptr(&layer.k_norm, stream)),
                    ptr(dptr(&buffers.inv_freq, stream)),
                    ptr(dptr(&layer.tail, stream)),
                    ptr(dptr(&layer.blocks, stream)),
                    ptr(ctrl),
                    int(qsa.heads, "QSA heads")?,
                    int(d, "QSA head dim")?,
                    int(spec.attention_rotary_dim, "rotary dim")?,
                    int(ratio, "QSA compress ratio")?,
                    fixed(Arg::F32(eps)),
                ],
                phase: Qwen4ResidentPhase::AttentionCore,
            });
            ops.push(RowsOp {
                function: kq.tail,
                grid: Box::new(move |m| (per_rows(m, 1), 1, 1)),
                block: (lanes, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    ptr(dptr(&scratch.qk, stream)),
                    ptr(dptr(&layer.tail, stream)),
                    ptr(ctrl),
                    rows_i32(1),
                    int(qsa.heads, "QSA heads")?,
                    int(d, "QSA head dim")?,
                    int(ratio, "QSA compress ratio")?,
                ],
                phase: Qwen4ResidentPhase::AttentionCore,
            });
            ops.push(RowsOp {
                function: kq.scores,
                grid: Box::new(move |m| (score_blocks, per_rows(m, 1), 1)),
                block: (QSA_SCORE_THREADS, 1, 1),
                shared: Box::new(move |_| query_bytes),
                args: vec![
                    ptr(dptr(&scratch.query, stream)),
                    ptr(dptr(&layer.blocks, stream)),
                    ptr(dptr(&scratch.scores, stream)),
                    ptr(ctrl),
                    int(qsa.heads, "QSA heads")?,
                    int(d, "QSA head dim")?,
                    int(ratio, "QSA compress ratio")?,
                    int(qsa.block_budget(), "QSA block budget")?,
                    int(max_blocks, "QSA score stride")?,
                    fixed(Arg::F32((d as f32).sqrt())),
                ],
                phase: Qwen4ResidentPhase::AttentionCore,
            });
            ops.push(RowsOp {
                function: kq.topk,
                grid: Box::new(move |m| (per_rows(m, 1), 1, 1)),
                block: (QSA_TOPK_THREADS, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    ptr(dptr(&scratch.scores, stream)),
                    ptr(dptr(&scratch.selected, stream)),
                    ptr(ctrl),
                    int(ratio, "QSA compress ratio")?,
                    int(qsa.block_budget(), "QSA block budget")?,
                    int(max_blocks, "QSA score stride")?,
                    int(qsa.max_selected(), "QSA selection stride")?,
                ],
                phase: Qwen4ResidentPhase::AttentionCore,
            });
            let stride = to_i32(qsa.max_selected(), "QSA selection stride")?;
            let (key_cache, value_cache, stride) = match (&scratch.staged, kq.stage) {
                (Some((keys, values)), Some(function)) => {
                    let cols = to_u32(qsa.max_selected(), "QSA stage grid")?;
                    let keys = dptr(keys, stream);
                    let values = dptr(values, stream);
                    // Populate query zero first, then look up its sorted selection
                    // in the same stream. A singleton never accesses a second row.
                    let passes = if anchor && scratch.selected.len() > cols as usize {
                        2
                    } else {
                        1
                    };
                    for pass in 0..passes {
                        ops.push(RowsOp {
                            function,
                            grid: Box::new(move |m| {
                                let rows = if passes == 1 {
                                    m
                                } else if pass == 0 {
                                    1
                                } else {
                                    (m - 1).max(1)
                                };
                                (cols, per_rows(rows, 1), 1)
                            }),
                            block: (256, 1, 1),
                            shared: Box::new(|_| 0),
                            args: vec![
                                ptr(key_cache),
                                ptr(value_cache),
                                ptr(ctrl),
                                ptr(dptr(&scratch.selected, stream)),
                                ptr(keys),
                                ptr(values),
                                fixed(Arg::I32(
                                    fmt * (to_i32(kv_width, "QSA KV width")?
                                        | if mixed_kv { 1 << 30 } else { 0 }),
                                )),
                                int(ratio, "QSA ratio")?,
                                int(qsa.block_budget(), "QSA block budget")?,
                                RowsArg::Rows(Box::new(move |m| {
                                    Arg::I32(if pass == 1 && m > 1 { -stride } else { stride })
                                })),
                            ],
                            phase: Qwen4ResidentPhase::AttentionCore,
                        });
                    }
                    (keys, values, -stride)
                }
                (None, None) => (key_cache, value_cache, stride),
                _ => return Err(invalid("missing QSA staging buffers")),
            };
            ops.push(RowsOp {
                function: kq.attention,
                grid: Box::new(move |m| (attention_heads, per_rows(m, 1), 1)),
                block: (attention_threads, 1, 1),
                shared: Box::new(move |_| selected_bytes),
                args: vec![
                    ptr(query),
                    ptr(key_cache),
                    ptr(value_cache),
                    ptr(attended),
                    ptr(ctrl),
                    ptr(dptr(&scratch.selected, stream)),
                    int(spec.attention_heads, "heads")?,
                    fixed(Arg::I32(
                        (if host_kv { 1 } else { fmt })
                            * (to_i32(spec.attention_kv_heads, "kv heads")?
                                | if mixed_kv && !host_kv { 1 << 30 } else { 0 }
                                | if rotate_v { 1 << 29 } else { 0 }
                                | if tile { 1 << 28 } else { 0 }),
                    )),
                    int(spec.attention_head_dim, "head dim")?,
                    fixed(Arg::F32(1.0 / (spec.attention_head_dim as f32).sqrt())),
                    int(ratio, "QSA compress ratio")?,
                    int(qsa.block_budget(), "QSA block budget")?,
                    fixed(Arg::I32(stride)),
                ],
                phase: Qwen4ResidentPhase::AttentionCore,
            });
            Ok(ops)
        };

        // Stream init.
        if let Some(rb) = &rows_buffers {
            rows_ops.push(RowsOp {
                function: k_init_rows,
                grid: elementwise_rows(ch),
                block: (ELEMENTWISE_THREADS, 1, 1),
                shared: Box::new(|_| 0),
                args: vec![
                    fixed(Arg::Ptr(dptr(&rb.input, stream))),
                    fixed(Arg::Ptr(dptr(&rb.state, stream))),
                    fixed(Arg::I32(h_i)),
                    fixed(Arg::I32(c_i)),
                    fixed(Arg::I32(to_i32(h + ple_dim, "input stride")?)),
                    rows_i32(1),
                ],
                phase: Qwen4ResidentPhase::HyperConnection,
            });
        }
        // The decode state ping-pongs between two buffers; `current` is the live
        // one. The first mixer reads the embedding itself (mode 2), unless the
        // PLE block runs first and needs the streams materialized.
        let hc_states = [
            dptr(&buffers.state, stream),
            dptr(&buffers.state_alt, stream),
        ];
        let mut current = 0usize;
        let ple_first = spec.ple.as_ref().is_some_and(|ple| ple.layer == 0);
        if ple_first {
            planner.launch(
                k_init,
                (blocks(ch, ELEMENTWISE_THREADS)?, 1, 1),
                (ELEMENTWISE_THREADS, 1, 1),
                0,
                vec![
                    planner.ptr(&buffers.input),
                    Arg::Ptr(hc_states[current]),
                    Arg::I32(h_i),
                    Arg::I32(c_i),
                ],
                Qwen4ResidentPhase::HyperConnection,
            );
        }

        // PLE parameters.
        let mut ple_gemvs = Vec::new();
        let mut ple_params = Vec::new();
        let ple_conv_state = match &spec.ple {
            Some(ple) => {
                ple_gemvs.push(upload_bf16(
                    &[(ple.kv_proj, (ch + h) * ple.embed_dim)],
                    "PLE kv_proj",
                )?);
                ple_params.push(upload_f32(ple.norm_key, ch, "PLE norm_key")?);
                ple_params.push(upload_f32(ple.norm_query, ch, "PLE norm_query")?);
                ple_params.push(upload_f32(ple.norm_conv, ch, "PLE norm_conv")?);
                ple_params.push(upload_f32(ple.conv_weight, ch * ple.kernel, "PLE conv")?);
                let history = (ple.kernel - 1) * ple.dilation;
                let state = zeros(history * ch, "allocate Qwen4 PLE conv state")?;
                resettable.push((dptr(&state, stream), history * ch * 4));
                Some(state)
            }
            None => None,
        };

        let mut layer_states = Vec::with_capacity(spec.layers.len());
        for (index, layer) in spec.layers.iter().enumerate() {
            let mut gemvs = Vec::new();
            let mut params = Vec::new();
            let mut descriptors = Vec::new();
            let mut tensors = Vec::new();
            let mut q8_tensors: Vec<Arc<Qwen4Q8ResidentTensor>> = Vec::new();
            let mut states = Vec::new();
            let mut kv_allocations = Vec::new();
            let identity = Qwen4ResidentLayerRotation::default();
            let site_rotations = rotations.get(index).unwrap_or(&identity);
            let rot_mixer_in = upload_rotation(site_rotations.mixer_in.as_ref(), &mut params)?;
            let rot_mixer_out = upload_rotation(site_rotations.mixer_out.as_ref(), &mut params)?;
            let rot_experts_in = upload_rotation(site_rotations.experts_in.as_ref(), &mut params)?;
            let rot_experts_down =
                upload_rotation(site_rotations.experts_down.as_ref(), &mut params)?;
            let mut corrections = LayerCorrections::new(&layer.lowrank_corrections, index)?;
            let mut keep = |linear: &Qwen4ResidentLinear| match linear {
                Qwen4ResidentLinear::Ternary(tensor) => tensors.push(Arc::clone(tensor)),
                Qwen4ResidentLinear::Q8(tensor) => q8_tensors.push(Arc::clone(tensor)),
            };
            if layer.attn_hc.inject.is_none() || layer.mlp_hc.inject.is_none() {
                return Err(invalid(format!(
                    "resident Qwen4 layer {index} hyper-connection has no inject weights"
                )));
            }

            // Pending residual update from the previous layer's MoE, then PLE.
            // (With layer capture the previous layer applied its update already.)
            let ple_here = spec.ple.as_ref().filter(|ple| ple.layer == index);
            let pending = index != 0 && fused_inject;
            let attn_mode = if index == 0 && !ple_first {
                2
            } else {
                i32::from(pending && ple_here.is_none())
            };
            if pending && ple_here.is_some() {
                inject(&mut planner, &buffers, hc_states[current])?;
                if let Some(rb) = &rows_buffers {
                    rows_ops.push(RowsOp {
                        function: k_inject_rows,
                        grid: elementwise_rows(ch),
                        block: (ELEMENTWISE_THREADS, 1, 1),
                        shared: Box::new(|_| 0),
                        args: vec![
                            fixed(Arg::Ptr(dptr(&rb.state, stream))),
                            fixed(Arg::Ptr(dptr(&rb.branch, stream))),
                            fixed(Arg::Ptr(dptr(&rb.low_inject, stream) + (r * 4) as u64)),
                            fixed(Arg::I32(h_i)),
                            fixed(Arg::I32(c_i)),
                            fixed(Arg::I32(to_i32(r + c, "inject stride")?)),
                            rows_i32(1),
                        ],
                        phase: Qwen4ResidentPhase::HyperConnection,
                    });
                }
            }
            if let (Some(ple), Some(conv_state)) = (ple_here, ple_conv_state.as_ref()) {
                gemv(
                    &mut planner,
                    &ple_gemvs[0],
                    dptr(&buffers.input, stream) + (h * 4) as u64,
                    dptr(&buffers.ple_kv, stream),
                    ch + h,
                    ple.embed_dim,
                    0,
                    0,
                    Qwen4ResidentPhase::Ple,
                )?;
                planner.launch(
                    k_ple_gate,
                    (c as u32, 1, 1),
                    (1024, 1, 1),
                    0,
                    vec![
                        planner.ptr(&buffers.ple_kv),
                        Arg::Ptr(hc_states[current]),
                        planner.ptr(&ple_params[0]),
                        planner.ptr(&ple_params[1]),
                        planner.ptr(&ple_params[2]),
                        planner.ptr(&buffers.ple_gated),
                        planner.ptr(&buffers.ple_normed),
                        Arg::I32(h_i),
                        Arg::I32(c_i),
                        Arg::F32(eps),
                    ],
                    Qwen4ResidentPhase::Ple,
                );
                planner.launch(
                    k_ple_conv,
                    (blocks(ch, ELEMENTWISE_THREADS)?, 1, 1),
                    (ELEMENTWISE_THREADS, 1, 1),
                    0,
                    vec![
                        Arg::Ptr(hc_states[current]),
                        planner.ptr(&buffers.ple_gated),
                        planner.ptr(&buffers.ple_normed),
                        planner.ptr(conv_state),
                        planner.ptr(&ple_params[3]),
                        Arg::I32(to_i32(ch, "PLE width")?),
                        Arg::I32(to_i32(ple.kernel, "PLE kernel")?),
                        Arg::I32(to_i32(ple.dilation, "PLE dilation")?),
                    ],
                    Qwen4ResidentPhase::Ple,
                );
                if let Some(rb) = &rows_buffers {
                    gemv_rows(
                        &mut rows_ops,
                        dptr(&ple_gemvs[0], stream),
                        dptr(&rb.input, stream) + (h * 4) as u64,
                        h + ple.embed_dim,
                        dptr(&rb.ple_kv, stream),
                        ch + h,
                        ple.embed_dim,
                        0,
                        0,
                        ch + h,
                        0,
                        Qwen4ResidentPhase::Ple,
                    )?;
                    rows_ops.push(RowsOp {
                        function: k_ple_gate_rows,
                        grid: Box::new(move |m| (c as u32, per_rows(m, 1), 1)),
                        block: (1024, 1, 1),
                        shared: Box::new(|_| 0),
                        args: vec![
                            fixed(Arg::Ptr(dptr(&rb.ple_kv, stream))),
                            fixed(Arg::Ptr(dptr(&rb.state, stream))),
                            fixed(Arg::Ptr(dptr(&ple_params[0], stream))),
                            fixed(Arg::Ptr(dptr(&ple_params[1], stream))),
                            fixed(Arg::Ptr(dptr(&ple_params[2], stream))),
                            fixed(Arg::Ptr(dptr(&rb.ple_gated, stream))),
                            fixed(Arg::Ptr(dptr(&rb.ple_normed, stream))),
                            fixed(Arg::I32(h_i)),
                            fixed(Arg::I32(c_i)),
                            fixed(Arg::F32(eps)),
                        ],
                        phase: Qwen4ResidentPhase::Ple,
                    });
                    let channel_blocks = blocks(ch, ELEMENTWISE_THREADS)?;
                    replay.ple = Some(rows_ops.len());
                    rows_ops.push(RowsOp {
                        function: k_ple_conv_rows,
                        grid: Box::new(move |_| (channel_blocks, 1, 1)),
                        block: (ELEMENTWISE_THREADS, 1, 1),
                        shared: Box::new(|_| 0),
                        args: vec![
                            fixed(Arg::Ptr(dptr(&rb.state, stream))),
                            fixed(Arg::Ptr(dptr(&rb.ple_gated, stream))),
                            fixed(Arg::Ptr(dptr(&rb.ple_normed, stream))),
                            fixed(Arg::Ptr(dptr(conv_state, stream))),
                            fixed(Arg::Ptr(dptr(&ple_params[3], stream))),
                            fixed(Arg::I32(to_i32(ch, "PLE width")?)),
                            fixed(Arg::I32(to_i32(ple.kernel, "PLE kernel")?)),
                            fixed(Arg::I32(to_i32(ple.dilation, "PLE dilation")?)),
                            rows_i32(1),
                        ],
                        phase: Qwen4ResidentPhase::Ple,
                    });
                }
            }

            // Attention hyper-connection.
            let (down, up, norm) = hyper_weights(&layer.attn_hc, "attention hyper-connection")?;
            let source = if attn_mode == 2 {
                dptr(&buffers.input, stream)
            } else {
                hc_states[current]
            };
            hyper(
                &mut planner,
                &buffers,
                source,
                hc_states[1 - current],
                attn_mode,
                &norm,
                &down,
                &up,
                r + c,
            )?;
            current = 1 - current;
            let rows_add = index != 0 && ple_here.is_none();
            if let Some(rb) = &rows_buffers {
                hyper_rows(&mut rows_ops, rb, &norm, rows_add, &down, &up, r + c)?;
            }
            gemvs.extend([down, up]);
            params.push(norm);

            // Mixer: u (buffers.mixed) -> branch.
            let mixed = dptr(&buffers.mixed, stream);
            match &layer.mixer {
                Qwen4ResidentMixerSpec::DeltaNet {
                    qkv,
                    z,
                    ba,
                    out,
                    conv_weight,
                    norm_weight,
                    dt_bias,
                    a_log,
                } => {
                    check_linear(qkv, conv_width, h, "DeltaNet qkv")?;
                    check_linear(z, value_width, h, "DeltaNet z")?;
                    check_linear(out, h, value_width, "DeltaNet out")?;
                    let mixer_in = rotate(
                        &mut planner,
                        rot_mixer_in,
                        mixed,
                        rot_buffers.as_ref().map(|scratch| &scratch.input),
                        1,
                        Qwen4ResidentPhase::DeltaNetProjection,
                    )?;
                    if let (Some(kernel), Qwen4ResidentLinear::Q8(q), Qwen4ResidentLinear::Q8(gate)) =
                        (k_fused_delta, qkv, z)
                        && mixed.is_multiple_of(16)
                        && q.rows == 8192
                        && gate.rows == 4096
                    {
                        // The Q8 members use the unrotated input, as in project_split.
                        let total = to_u32(q.rows + gate.rows, "DeltaNet joint rows")?;
                        planner.launch(
                            kernel,
                            (total.div_ceil(delta_warps), 1, 1),
                            (delta_warps * 32, 1, 1),
                            0,
                            vec![
                                planner.ptr(&q.codes),
                                planner.ptr(&q.scales),
                                planner.ptr(&gate.codes),
                                planner.ptr(&gate.scales),
                                Arg::Ptr(mixed),
                                planner.ptr(&buffers.qkv),
                                planner.ptr(&buffers.z),
                                Arg::U32(to_u32(q.rows, "DeltaNet split")?),
                                Arg::U32(total),
                            ],
                            Qwen4ResidentPhase::DeltaNetProjection,
                        );
                    } else {
                        descriptors.extend(project_split(
                            &mut planner,
                            &[
                                (qkv, dptr(&buffers.qkv, stream)),
                                (z, dptr(&buffers.z, stream)),
                            ],
                            mixer_in,
                            mixed,
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?);
                    }
                    for (target, output, rows) in [
                        (Qwen4LowRankTarget::DeltaNetQkv, &buffers.qkv, conv_width),
                        (Qwen4LowRankTarget::DeltaNetZ, &buffers.z, value_width),
                    ] {
                        corrector.decode(
                            &mut planner,
                            &mut corrections,
                            target,
                            (1, rows, h),
                            Site::linear(mixed, h, dptr(output, stream), rows),
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?;
                    }
                    let ba_weight = upload_bf16(&[(ba, 2 * value_heads * h)], "DeltaNet b|a")?;
                    let kernel = spec.deltanet_conv_kernel;
                    let conv_w = upload_f32(conv_weight, conv_width * kernel, "DeltaNet conv")?;
                    let norm_w =
                        upload_f32(norm_weight, spec.deltanet_value_head_dim, "DeltaNet norm")?;
                    let dt = upload_f32(dt_bias, value_heads, "DeltaNet dt_bias")?;
                    let alog = upload_f32(a_log, value_heads, "DeltaNet A_log")?;
                    // A ring of each channel's last `kernel` inputs (see `conv_ring`).
                    let conv_state = zeros(conv_width * kernel, "allocate DeltaNet conv state")?;
                    let dk = spec.deltanet_key_head_dim;
                    let dv = spec.deltanet_value_head_dim;
                    let recurrent = zeros(value_heads * dk * dv, "allocate DeltaNet state")?;
                    resettable.push((dptr(&conv_state, stream), conv_width * kernel * 4));
                    resettable.push((dptr(&recurrent, stream), value_heads * dk * dv * 4));
                    // b|a GEMV, conv, prep, recurrence and gated norm: one launch.
                    planner.launch(
                        k_deltanet,
                        (to_u32(value_heads, "value heads")?, 1, 1),
                        (DELTANET_LANES, 1, 1),
                        0,
                        vec![
                            planner.ptr(&buffers.qkv),
                            planner.ptr(&buffers.z),
                            Arg::Ptr(mixed),
                            planner.ptr(&ba_weight),
                            planner.ptr(&conv_state),
                            planner.ptr(&conv_w),
                            planner.ptr(&recurrent),
                            planner.ptr(&alog),
                            planner.ptr(&dt),
                            planner.ptr(&norm_w),
                            planner.ptr(&buffers.gated),
                            planner.ptr(&buffers.ctrl),
                            Arg::I32(to_i32(spec.deltanet_key_heads, "key heads")?),
                            Arg::I32(to_i32(value_heads, "value heads")?),
                            Arg::I32(h_i),
                            Arg::I32(to_i32(kernel, "conv kernel")?),
                            Arg::F32(1.0 / (dk as f32).sqrt()),
                            Arg::F32(eps),
                        ],
                        Qwen4ResidentPhase::DeltaNetCore,
                    );
                    let gated = dptr(&buffers.gated, stream);
                    let mixer_out = rotate(
                        &mut planner,
                        rot_mixer_out,
                        gated,
                        rot_buffers.as_ref().map(|scratch| &scratch.mixer_out),
                        1,
                        Qwen4ResidentPhase::DeltaNetProjection,
                    )?;
                    descriptors.extend(project_split(
                        &mut planner,
                        &[(out, dptr(&buffers.branch, stream))],
                        mixer_out,
                        gated,
                        Qwen4ResidentPhase::DeltaNetProjection,
                    )?);
                    corrector.decode(
                        &mut planner,
                        &mut corrections,
                        Qwen4LowRankTarget::DeltaNetOut,
                        (1, h, value_width),
                        Site::linear(
                            dptr(&buffers.gated, stream),
                            value_width,
                            dptr(&buffers.branch, stream),
                            h,
                        ),
                        Qwen4ResidentPhase::DeltaNetProjection,
                    )?;
                    if let Some(rb) = &rows_buffers {
                        let n = chunk;
                        let rows_in = rotate_rows(
                            &mut rows_ops,
                            rot_mixer_in,
                            dptr(&rb.mixed, stream),
                            rot_rows.as_ref().map(|scratch| &scratch.input),
                            1,
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?;
                        descriptors.extend(project_rows_split(
                            &mut rows_ops,
                            &[(qkv, dptr(&rb.qkv, stream)), (z, dptr(&rb.z, stream))],
                            rows_in,
                            dptr(&rb.mixed, stream),
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?);
                        for (target, output, rows) in [
                            (Qwen4LowRankTarget::DeltaNetQkv, &rb.qkv, conv_width),
                            (Qwen4LowRankTarget::DeltaNetZ, &rb.z, value_width),
                        ] {
                            corrector.rows(
                                stream,
                                &mut rows_ops,
                                &mut corrections,
                                target,
                                (1, rows, h),
                                Site::linear(
                                    dptr(&rb.mixed, stream),
                                    h,
                                    dptr(output, stream),
                                    rows,
                                ),
                                Qwen4ResidentPhase::DeltaNetProjection,
                            )?;
                        }
                        gemv_rows(
                            &mut rows_ops,
                            dptr(&ba_weight, stream),
                            dptr(&rb.mixed, stream),
                            h,
                            dptr(&rb.ba, stream),
                            2 * value_heads,
                            h,
                            0,
                            0,
                            value_heads,
                            n * value_heads,
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?;
                        let conv_blocks = blocks(conv_width, ELEMENTWISE_THREADS)?;
                        let conv_index = rows_ops.len();
                        rows_ops.push(RowsOp {
                            function: k_conv_rows,
                            grid: Box::new(move |_| (conv_blocks, 1, 1)),
                            block: (ELEMENTWISE_THREADS, 1, 1),
                            shared: Box::new(|_| 0),
                            args: vec![
                                fixed(Arg::Ptr(dptr(&rb.qkv, stream))),
                                fixed(Arg::Ptr(dptr(&conv_state, stream))),
                                fixed(Arg::Ptr(dptr(&conv_w, stream))),
                                fixed(Arg::Ptr(dptr(&rb.convolved, stream))),
                                fixed(Arg::Ptr(dptr(&rb.ctrl, stream))),
                                fixed(Arg::I32(to_i32(conv_width, "conv width")?)),
                                fixed(Arg::I32(to_i32(kernel, "conv kernel")?)),
                                rows_i32(1),
                            ],
                            phase: Qwen4ResidentPhase::DeltaNetCore,
                        });
                        let ba_rows = dptr(&rb.ba, stream);
                        let prep_blocks = to_u32(spec.deltanet_key_heads + 1, "prep blocks")?;
                        rows_ops.push(RowsOp {
                            function: k_prep_rows,
                            grid: Box::new(move |m| (prep_blocks, per_rows(m, 1), 1)),
                            block: (DELTANET_LANES, 1, 1),
                            shared: Box::new(|_| 0),
                            args: vec![
                                fixed(Arg::Ptr(dptr(&rb.convolved, stream))),
                                fixed(Arg::Ptr(ba_rows)),
                                fixed(Arg::I32(to_i32(n * value_heads, "a offset")?)),
                                fixed(Arg::Ptr(dptr(&alog, stream))),
                                fixed(Arg::Ptr(dptr(&dt, stream))),
                                fixed(Arg::Ptr(dptr(&rb.kk, stream))),
                                fixed(Arg::Ptr(dptr(&rb.qq, stream))),
                                fixed(Arg::Ptr(dptr(&rb.beta, stream))),
                                fixed(Arg::Ptr(dptr(&rb.decay, stream))),
                                fixed(Arg::I32(to_i32(spec.deltanet_key_heads, "key heads")?)),
                                fixed(Arg::I32(to_i32(value_heads, "value heads")?)),
                                fixed(Arg::I32(to_i32(conv_width, "conv width")?)),
                                fixed(Arg::F32(1.0 / (dk as f32).sqrt())),
                            ],
                            phase: Qwen4ResidentPhase::DeltaNetCore,
                        });
                        let heads_u = to_u32(value_heads, "value heads")?;
                        let lanes_u = to_u32(dv / 32, "lane blocks")?;
                        rows_ops.push(RowsOp {
                            function: k_recurrent_rows,
                            grid: Box::new(move |_| (heads_u, lanes_u, 1)),
                            block: (32, 1, 1),
                            shared: Box::new(|_| 0),
                            args: vec![
                                fixed(Arg::Ptr(dptr(&recurrent, stream))),
                                fixed(Arg::Ptr(dptr(&rb.kk, stream))),
                                fixed(Arg::Ptr(dptr(&rb.qq, stream))),
                                fixed(Arg::Ptr(
                                    dptr(&rb.convolved, stream) + (2 * key_width * 4) as u64,
                                )),
                                fixed(Arg::Ptr(dptr(&rb.beta, stream))),
                                fixed(Arg::Ptr(dptr(&rb.decay, stream))),
                                fixed(Arg::Ptr(dptr(&rb.core, stream))),
                                fixed(Arg::U32(to_u32(dv, "value head dim")?)),
                                fixed(Arg::U32(to_u32(
                                    value_heads / spec.deltanet_key_heads,
                                    "group",
                                )?)),
                                rows_u32(1),
                                fixed(Arg::U32(to_u32(key_width, "key width")?)),
                                fixed(Arg::U32(to_u32(conv_width, "conv width")?)),
                                fixed(Arg::U32(heads_u)),
                                fixed(Arg::U32(1)),
                            ],
                            phase: Qwen4ResidentPhase::DeltaNetCore,
                        });
                        rows_ops.push(RowsOp {
                            function: k_gated_norm_rows,
                            grid: Box::new(move |m| (heads_u, per_rows(m, 1), 1)),
                            block: (to_u32(dv.max(64), "value head dim")?, 1, 1),
                            shared: Box::new(|_| 0),
                            args: vec![
                                fixed(Arg::Ptr(dptr(&rb.core, stream))),
                                fixed(Arg::Ptr(dptr(&rb.z, stream))),
                                fixed(Arg::Ptr(dptr(&norm_w, stream))),
                                fixed(Arg::Ptr(dptr(&rb.gated, stream))),
                                fixed(Arg::I32(to_i32(dv, "value head dim")?)),
                                fixed(Arg::F32(eps)),
                            ],
                            phase: Qwen4ResidentPhase::DeltaNetCore,
                        });
                        replay.delta.push(conv_index);
                        let rows_out = rotate_rows(
                            &mut rows_ops,
                            rot_mixer_out,
                            dptr(&rb.gated, stream),
                            rot_rows.as_ref().map(|scratch| &scratch.mixer_out),
                            1,
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?;
                        descriptors.extend(project_rows_split(
                            &mut rows_ops,
                            &[(out, dptr(&rb.branch, stream))],
                            rows_out,
                            dptr(&rb.gated, stream),
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?);
                        corrector.rows(
                            stream,
                            &mut rows_ops,
                            &mut corrections,
                            Qwen4LowRankTarget::DeltaNetOut,
                            (1, h, value_width),
                            Site::linear(
                                dptr(&rb.gated, stream),
                                value_width,
                                dptr(&rb.branch, stream),
                                h,
                            ),
                            Qwen4ResidentPhase::DeltaNetProjection,
                        )?;
                    }
                    gemvs.push(ba_weight);
                    params.extend([conv_w, norm_w, dt, alog]);
                    states.extend([conv_state, recurrent]);
                    for linear in [qkv, z, out] {
                        keep(linear);
                    }
                }
                Qwen4ResidentMixerSpec::Attention {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                } => {
                    check_linear(q, 2 * query_width, h, "attention q")?;
                    check_linear(k, kv_width, h, "attention k")?;
                    check_linear(v, kv_width, h, "attention v")?;
                    check_linear(o, h, query_width, "attention o")?;
                    let mixer_in = rotate(
                        &mut planner,
                        rot_mixer_in,
                        mixed,
                        rot_buffers.as_ref().map(|scratch| &scratch.input),
                        1,
                        Qwen4ResidentPhase::AttentionProjection,
                    )?;
                    descriptors.extend(project_split(
                        &mut planner,
                        &[
                            (q, dptr(&buffers.fused_query, stream)),
                            (k, dptr(&buffers.key, stream)),
                            (v, dptr(&buffers.value, stream)),
                        ],
                        mixer_in,
                        mixed,
                        Qwen4ResidentPhase::AttentionProjection,
                    )?);
                    for (target, output, rows) in [
                        (
                            Qwen4LowRankTarget::AttentionQ,
                            &buffers.fused_query,
                            2 * query_width,
                        ),
                        (Qwen4LowRankTarget::AttentionK, &buffers.key, kv_width),
                        (Qwen4LowRankTarget::AttentionV, &buffers.value, kv_width),
                    ] {
                        corrector.decode(
                            &mut planner,
                            &mut corrections,
                            target,
                            (1, rows, h),
                            Site::linear(mixed, h, dptr(output, stream), rows),
                            Qwen4ResidentPhase::AttentionProjection,
                        )?;
                    }
                    let head_dim = spec.attention_head_dim;
                    let qn = upload_f32(q_norm, head_dim, "attention q_norm")?;
                    let kn = upload_f32(k_norm, head_dim, "attention k_norm")?;
                    let kv_elements = spec
                        .max_context
                        .checked_mul(kv_width)
                        .ok_or_else(|| invalid("KV allocation overflow"))?;
                    let key_cache =
                        Kv::allocate(stream, kv_elements, half_kv, host_kv, kw, reserve)?;
                    let value_cache =
                        Kv::allocate(stream, kv_elements, half_kv, host_kv, vw, reserve)?;
                    let kv_arg = to_i32(spec.attention_kv_heads, "kv heads")?
                        | if packed { i32::MIN } else { 0 }
                        | if mixed_kv { 1 << 30 } else { 0 }
                        | if rotate_v { 1 << 28 } else { 0 };
                    let threads = to_u32(head_dim, "head dim")?;
                    planner.launch(
                        k_attn_prep,
                        (
                            to_u32(
                                spec.attention_heads + spec.attention_kv_heads,
                                "prep blocks",
                            )?,
                            1,
                            1,
                        ),
                        (threads, 1, 1),
                        threads * 4,
                        vec![
                            planner.ptr(&buffers.fused_query),
                            planner.ptr(&buffers.key),
                            planner.ptr(&buffers.value),
                            planner.ptr(&qn),
                            planner.ptr(&kn),
                            planner.ptr(&buffers.inv_freq),
                            planner.ptr(&buffers.query),
                            planner.ptr(&buffers.attention_gate),
                            Arg::Ptr(key_cache.ptr(stream)),
                            Arg::Ptr(value_cache.ptr(stream)),
                            planner.ptr(&buffers.ctrl),
                            Arg::I32(to_i32(spec.attention_heads, "heads")?),
                            Arg::I32(kv_arg),
                            Arg::I32(to_i32(head_dim, "head dim")?),
                            Arg::I32(to_i32(spec.attention_rotary_dim, "rotary dim")?),
                            Arg::F32(eps),
                        ],
                        Qwen4ResidentPhase::AttentionCore,
                    );
                    // With QSA, this layer's indexer weights and state.
                    let qsa_layer = match (qsa, &qsa_buffers) {
                        (Some(qsa), Some(_)) => {
                            let indexer = qsa.indexers[index].as_ref().ok_or_else(|| {
                                invalid(format!("resident Qwen4 layer {index} has no QSA indexer"))
                            })?;
                            let d = qsa.head_dim;
                            Some(QsaLayer {
                                qk_proj: upload_bf16(
                                    &[(indexer.qk_proj, (qsa.heads + 1) * d * h)],
                                    "QSA index_qk_proj",
                                )?,
                                q_norm: upload_f32(indexer.q_norm, d, "QSA q_layernorm")?,
                                k_norm: upload_f32(indexer.k_norm, d, "QSA k_layernorm")?,
                                blocks: zeros(
                                    spec.max_context / qsa.compress_ratio * d,
                                    "allocate Qwen4 QSA block keys",
                                )?,
                                tail: zeros(
                                    qsa.compress_ratio * d,
                                    "allocate Qwen4 QSA tail keys",
                                )?,
                            })
                        }
                        _ => None,
                    };
                    if let (Some(layer_qsa), Some((scratch, _))) = (&qsa_layer, &qsa_buffers) {
                        let ops = qsa_attention_ops(
                            layer_qsa,
                            scratch,
                            dptr(&buffers.ctrl, stream),
                            mixed,
                            dptr(&buffers.query, stream),
                            key_cache.ptr(stream),
                            value_cache.ptr(stream),
                            dptr(&buffers.attended, stream),
                        )?;
                        planner.ops.extend(ops.iter().map(|op| op.instantiate(1)));
                    } else {
                        planner.launch(
                            k_attention,
                            (to_u32(spec.attention_heads, "heads")?, 1, 1),
                            (threads, 1, 1),
                            to_u32(spec.max_context * 4, "attention scores")?,
                            vec![
                                planner.ptr(&buffers.query),
                                Arg::Ptr(key_cache.ptr(stream)),
                                Arg::Ptr(value_cache.ptr(stream)),
                                planner.ptr(&buffers.attended),
                                planner.ptr(&buffers.ctrl),
                                Arg::I32(to_i32(spec.attention_heads, "heads")?),
                                Arg::I32(to_i32(spec.attention_kv_heads, "kv heads")?),
                                Arg::I32(to_i32(head_dim, "head dim")?),
                                Arg::F32(1.0 / (head_dim as f32).sqrt()),
                            ],
                            Qwen4ResidentPhase::AttentionCore,
                        );
                    }
                    planner.launch(
                        k_sigmoid_mul,
                        (blocks(query_width, ELEMENTWISE_THREADS)?, 1, 1),
                        (ELEMENTWISE_THREADS, 1, 1),
                        0,
                        vec![
                            planner.ptr(&buffers.attended),
                            planner.ptr(&buffers.attention_gate),
                            Arg::I32(to_i32(query_width, "query width")?),
                        ],
                        Qwen4ResidentPhase::AttentionCore,
                    );
                    let attended = dptr(&buffers.attended, stream);
                    let mixer_out = rotate(
                        &mut planner,
                        rot_mixer_out,
                        attended,
                        rot_buffers.as_ref().map(|scratch| &scratch.mixer_out),
                        1,
                        Qwen4ResidentPhase::AttentionProjection,
                    )?;
                    descriptors.extend(project_split(
                        &mut planner,
                        &[(o, dptr(&buffers.branch, stream))],
                        mixer_out,
                        attended,
                        Qwen4ResidentPhase::AttentionProjection,
                    )?);
                    corrector.decode(
                        &mut planner,
                        &mut corrections,
                        Qwen4LowRankTarget::AttentionO,
                        (1, h, query_width),
                        Site::linear(
                            dptr(&buffers.attended, stream),
                            query_width,
                            dptr(&buffers.branch, stream),
                            h,
                        ),
                        Qwen4ResidentPhase::AttentionProjection,
                    )?;
                    if let Some(rb) = &rows_buffers {
                        let rows_in = rotate_rows(
                            &mut rows_ops,
                            rot_mixer_in,
                            dptr(&rb.mixed, stream),
                            rot_rows.as_ref().map(|scratch| &scratch.input),
                            1,
                            Qwen4ResidentPhase::AttentionProjection,
                        )?;
                        descriptors.extend(project_rows_split(
                            &mut rows_ops,
                            &[
                                (q, dptr(&rb.fused_query, stream)),
                                (k, dptr(&rb.key, stream)),
                                (v, dptr(&rb.value, stream)),
                            ],
                            rows_in,
                            dptr(&rb.mixed, stream),
                            Qwen4ResidentPhase::AttentionProjection,
                        )?);
                        for (target, output, rows) in [
                            (
                                Qwen4LowRankTarget::AttentionQ,
                                &rb.fused_query,
                                2 * query_width,
                            ),
                            (Qwen4LowRankTarget::AttentionK, &rb.key, kv_width),
                            (Qwen4LowRankTarget::AttentionV, &rb.value, kv_width),
                        ] {
                            corrector.rows(
                                stream,
                                &mut rows_ops,
                                &mut corrections,
                                target,
                                (1, rows, h),
                                Site::linear(
                                    dptr(&rb.mixed, stream),
                                    h,
                                    dptr(output, stream),
                                    rows,
                                ),
                                Qwen4ResidentPhase::AttentionProjection,
                            )?;
                        }
                        let prep_blocks = to_u32(
                            spec.attention_heads + spec.attention_kv_heads,
                            "prep blocks",
                        )?;
                        rows_ops.push(RowsOp {
                            function: k_attn_prep_rows,
                            grid: Box::new(move |m| (prep_blocks, per_rows(m, 1), 1)),
                            block: (threads, 1, 1),
                            shared: Box::new(move |_| threads * 4),
                            args: vec![
                                fixed(Arg::Ptr(dptr(&rb.fused_query, stream))),
                                fixed(Arg::Ptr(dptr(&rb.key, stream))),
                                fixed(Arg::Ptr(dptr(&rb.value, stream))),
                                fixed(Arg::Ptr(dptr(&qn, stream))),
                                fixed(Arg::Ptr(dptr(&kn, stream))),
                                fixed(Arg::Ptr(dptr(&buffers.inv_freq, stream))),
                                fixed(Arg::Ptr(dptr(&rb.query, stream))),
                                fixed(Arg::Ptr(dptr(&rb.attention_gate, stream))),
                                fixed(Arg::Ptr(key_cache.ptr(stream))),
                                fixed(Arg::Ptr(value_cache.ptr(stream))),
                                fixed(Arg::Ptr(dptr(&rb.ctrl, stream))),
                                fixed(Arg::I32(to_i32(spec.attention_heads, "heads")?)),
                                fixed(Arg::I32(kv_arg)),
                                fixed(Arg::I32(to_i32(head_dim, "head dim")?)),
                                fixed(Arg::I32(to_i32(spec.attention_rotary_dim, "rotary dim")?)),
                                fixed(Arg::F32(eps)),
                            ],
                            phase: Qwen4ResidentPhase::AttentionCore,
                        });
                        if let (Some(layer_qsa), Some((_, Some(scratch)))) =
                            (&qsa_layer, &qsa_buffers)
                        {
                            rows_ops.extend(qsa_attention_ops(
                                layer_qsa,
                                scratch,
                                dptr(&rb.ctrl, stream),
                                dptr(&rb.mixed, stream),
                                dptr(&rb.query, stream),
                                key_cache.ptr(stream),
                                value_cache.ptr(stream),
                                dptr(&rb.attended, stream),
                            )?);
                        } else {
                            let heads_u = to_u32(spec.attention_heads, "heads")?;
                            let score_bytes = to_u32(spec.max_context * 4, "attention scores")?;
                            rows_ops.push(RowsOp {
                                function: k_attention_rows,
                                grid: Box::new(move |m| (heads_u, per_rows(m, 1), 1)),
                                block: (threads, 1, 1),
                                shared: Box::new(move |_| score_bytes),
                                args: vec![
                                    fixed(Arg::Ptr(dptr(&rb.query, stream))),
                                    fixed(Arg::Ptr(key_cache.ptr(stream))),
                                    fixed(Arg::Ptr(value_cache.ptr(stream))),
                                    fixed(Arg::Ptr(dptr(&rb.attended, stream))),
                                    fixed(Arg::Ptr(dptr(&rb.ctrl, stream))),
                                    fixed(Arg::I32(to_i32(spec.attention_heads, "heads")?)),
                                    fixed(Arg::I32(to_i32(spec.attention_kv_heads, "kv heads")?)),
                                    fixed(Arg::I32(to_i32(head_dim, "head dim")?)),
                                    fixed(Arg::F32(1.0 / (head_dim as f32).sqrt())),
                                ],
                                phase: Qwen4ResidentPhase::AttentionCore,
                            });
                        }
                        rows_ops.push(RowsOp {
                            function: k_sigmoid_mul,
                            grid: elementwise_rows(query_width),
                            block: (ELEMENTWISE_THREADS, 1, 1),
                            shared: Box::new(|_| 0),
                            args: vec![
                                fixed(Arg::Ptr(dptr(&rb.attended, stream))),
                                fixed(Arg::Ptr(dptr(&rb.attention_gate, stream))),
                                rows_i32(query_width),
                            ],
                            phase: Qwen4ResidentPhase::AttentionCore,
                        });
                        let rows_out = rotate_rows(
                            &mut rows_ops,
                            rot_mixer_out,
                            dptr(&rb.attended, stream),
                            rot_rows.as_ref().map(|scratch| &scratch.mixer_out),
                            1,
                            Qwen4ResidentPhase::AttentionProjection,
                        )?;
                        descriptors.extend(project_rows_split(
                            &mut rows_ops,
                            &[(o, dptr(&rb.branch, stream))],
                            rows_out,
                            dptr(&rb.attended, stream),
                            Qwen4ResidentPhase::AttentionProjection,
                        )?);
                        corrector.rows(
                            stream,
                            &mut rows_ops,
                            &mut corrections,
                            Qwen4LowRankTarget::AttentionO,
                            (1, h, query_width),
                            Site::linear(
                                dptr(&rb.attended, stream),
                                query_width,
                                dptr(&rb.branch, stream),
                                h,
                            ),
                            Qwen4ResidentPhase::AttentionProjection,
                        )?;
                    }
                    params.extend([qn, kn]);
                    kv_allocations.extend([key_cache, value_cache]);
                    if let Some(layer_qsa) = qsa_layer {
                        gemvs.push(layer_qsa.qk_proj);
                        params.extend([layer_qsa.q_norm, layer_qsa.k_norm]);
                        states.extend([layer_qsa.blocks, layer_qsa.tail]);
                    }
                    for linear in [q, k, v, o] {
                        keep(linear);
                    }
                }
            }

            // MoE hyper-connection: apply the mixer's update, norm, mix.
            let (down, up, norm) = hyper_weights(&layer.mlp_hc, "MoE hyper-connection")?;
            if !fused_inject {
                inject(&mut planner, &buffers, hc_states[current])?;
            }
            hyper(
                &mut planner,
                &buffers,
                hc_states[current],
                hc_states[1 - current],
                i32::from(fused_inject),
                &norm,
                &down,
                &up,
                r + c,
            )?;
            current = 1 - current;
            if let Some(rb) = &rows_buffers {
                hyper_rows(&mut rows_ops, rb, &norm, true, &down, &up, r + c)?;
            }
            gemvs.extend([down, up]);
            params.push(norm);

            // MoE: router (+ shared gate) -> top-k -> experts (+ shared) -> combine.
            // The shared expert is the stack's last expert, or (Q8_0) its own two
            // GEMVs writing slot `top_k` directly.
            let shared_q8 = layer.shared_expert.as_ref();
            if let Some(shared) = shared_q8 {
                check_q8(&shared.gate_up, 2 * inter, h, "shared expert gate_up")?;
                check_q8(&shared.down, h, inter, "shared expert down")?;
            }
            let stacked = if shared_q8.is_some() {
                experts
            } else {
                experts + 1
            };
            let stacked_slots = if shared_q8.is_some() { top_k } else { slots };
            let gate_up_table = check(
                &layer.experts_gate_up,
                stacked * 2 * inter,
                h,
                "expert gate_up",
            )?;
            let down_table = check(&layer.experts_down, stacked * h, inter, "expert down")?;
            let staged = k_stage.filter(|_| {
                [&layer.experts_gate_up, &layer.experts_down]
                    .iter()
                    .all(|t| uniform_b3(t) && t.plane_count == 2 * t.tile_count)
            });
            let (k_experts, k_experts_rows) =
                if uniform_b3(&layer.experts_gate_up) && uniform_b3(&layer.experts_down) {
                    (uniform_kernels[2], uniform_kernels[3])
                } else {
                    (k_experts, k_experts_rows)
                };
            let router = upload_bf16(&[(layer.router, (experts + 1) * h)], "router")?;
            gemv(
                &mut planner,
                &router,
                mixed,
                dptr(&buffers.router_logits, stream),
                experts + 1,
                h,
                0,
                0,
                Qwen4ResidentPhase::Router,
            )?;
            planner.launch(
                k_router,
                (1, 1, 1),
                (128, 1, 1),
                0,
                vec![
                    planner.ptr(&buffers.router_logits),
                    planner.ptr(&buffers.expert_ids),
                    planner.ptr(&buffers.expert_weights),
                    Arg::U32(1),
                    Arg::U32(to_u32(experts, "experts")?),
                    Arg::U32(to_u32(top_k, "top-k")?),
                ],
                Qwen4ResidentPhase::Router,
            );
            let gate_up_desc = stream
                .clone_htod(&salt_stream_descriptor(
                    &layer.experts_gate_up,
                    stream,
                    0,
                    0,
                )?)
                .map_err(|error| driver_err("upload expert descriptor", &error))?;
            let down_desc = stream
                .clone_htod(&salt_stream_descriptor(&layer.experts_down, stream, 0, 0)?)
                .map_err(|error| driver_err("upload expert descriptor", &error))?;
            let expert_launch = |planner: &mut Planner<'_>,
                                 descriptor: &CudaSlice<u64>,
                                 input: &CudaSlice<f32>,
                                 output: &CudaSlice<f32>,
                                 rows_per_expert: usize,
                                 stride: usize,
                                 k: usize,
                                 table: u32|
             -> Result<(), BackendError> {
                let total = to_u32(stacked_slots * rows_per_expert, "expert rows")?;
                let warps = if staged.is_some() {
                    expert_warps
                } else {
                    SALT_V2_STREAM_WARPS
                };
                planner.launch(
                    staged.unwrap_or(k_experts),
                    (total.div_ceil(warps), 1, 1),
                    (warps * 32, 1, 1),
                    if staged.is_some() {
                        to_u32(k * 4, "expert input")?
                    } else {
                        SALT_V2_B3_TABLE_BYTES + table * SALT_V2_STREAM_WARPS
                    },
                    vec![
                        planner.ptr(input),
                        planner.ptr(descriptor),
                        planner.ptr(&buffers.expert_ids),
                        planner.ptr(output),
                        Arg::U32(to_u32(stacked_slots, "slots")?),
                        Arg::U32(to_u32(rows_per_expert, "rows per expert")?),
                        Arg::U32(to_u32(stacked, "experts")?),
                        Arg::U32(1),
                        Arg::U32(to_u32(stride, "expert stride")?),
                        Arg::U32(to_u32(k, "expert width")?),
                        Arg::U32(table),
                    ],
                    Qwen4ResidentPhase::Experts,
                );
                Ok(())
            };
            rotate(
                &mut planner,
                rot_experts_in,
                mixed,
                rot_buffers.as_ref().map(|scratch| &scratch.input),
                1,
                Qwen4ResidentPhase::Experts,
            )?;
            expert_launch(
                &mut planner,
                &gate_up_desc,
                match (&rot_experts_in, &rot_buffers) {
                    (Some(_), Some(scratch)) => &scratch.input,
                    _ => &buffers.mixed,
                },
                &buffers.expert_gate_up,
                2 * inter,
                0,
                h,
                gate_up_table,
            )?;
            if let Some(shared) = shared_q8 {
                q8(
                    &mut planner,
                    &shared.gate_up,
                    mixed,
                    dptr(&buffers.expert_gate_up, stream) + (top_k * 2 * inter * 4) as u64,
                    Qwen4ResidentPhase::Experts,
                )?;
            }
            // Expert corrections: the routed slots by their expert id, then the
            // shared slot's gate rows, up rows and down output.
            let gate_up_sites = |x: sys::CUdeviceptr,
                                 x_token: usize,
                                 y: sys::CUdeviceptr,
                                 ids: sys::CUdeviceptr| {
                let y_token = slots * 2 * inter;
                let shared = |offset: usize| {
                    Site::linear(
                        x,
                        x_token,
                        y + ((top_k * 2 * inter + offset) * 4) as u64,
                        y_token,
                    )
                };
                [
                    (
                        Qwen4LowRankTarget::ExpertsGateUp,
                        (experts, 2 * inter, h),
                        Site {
                            x,
                            x_token,
                            x_slot: 0,
                            y,
                            y_token,
                            y_slot: 2 * inter,
                            ids,
                            ids_token: top_k,
                            slots: top_k,
                        },
                    ),
                    (Qwen4LowRankTarget::SharedGate, (1, inter, h), shared(0)),
                    (Qwen4LowRankTarget::SharedUp, (1, inter, h), shared(inter)),
                ]
            };
            let down_sites = |x: sys::CUdeviceptr, y: sys::CUdeviceptr, ids: sys::CUdeviceptr| {
                [
                    (
                        Qwen4LowRankTarget::ExpertsDown,
                        (experts, h, inter),
                        Site {
                            x,
                            x_token: slots * inter,
                            x_slot: inter,
                            y,
                            y_token: slots * h,
                            y_slot: h,
                            ids,
                            ids_token: top_k,
                            slots: top_k,
                        },
                    ),
                    (
                        Qwen4LowRankTarget::SharedDown,
                        (1, h, inter),
                        Site::linear(
                            x + (top_k * inter * 4) as u64,
                            slots * inter,
                            y + (top_k * h * 4) as u64,
                            slots * h,
                        ),
                    ),
                ]
            };
            for (target, geometry, site) in gate_up_sites(
                mixed,
                h,
                dptr(&buffers.expert_gate_up, stream),
                dptr(&buffers.expert_ids, stream),
            ) {
                corrector.decode(
                    &mut planner,
                    &mut corrections,
                    target,
                    geometry,
                    site,
                    Qwen4ResidentPhase::Experts,
                )?;
            }
            planner.launch(
                k_swiglu,
                (blocks(slots * inter, ELEMENTWISE_THREADS)?, 1, 1),
                (ELEMENTWISE_THREADS, 1, 1),
                0,
                vec![
                    planner.ptr(&buffers.expert_gate_up),
                    planner.ptr(&buffers.expert_act),
                    Arg::U32(to_u32(slots, "slots")?),
                    Arg::U32(to_u32(inter, "intermediate")?),
                ],
                Qwen4ResidentPhase::MoeGlue,
            );
            rotate(
                &mut planner,
                rot_experts_down,
                dptr(&buffers.expert_act, stream),
                rot_buffers.as_ref().map(|scratch| &scratch.expert_act),
                slots,
                Qwen4ResidentPhase::Experts,
            )?;
            expert_launch(
                &mut planner,
                &down_desc,
                match (&rot_experts_down, &rot_buffers) {
                    (Some(_), Some(scratch)) => &scratch.expert_act,
                    _ => &buffers.expert_act,
                },
                &buffers.expert_out,
                h,
                inter,
                inter,
                down_table,
            )?;
            if let (Some(kernel), Some(shared)) = (k_fused, shared_q8)
                && layer.lowrank_corrections.is_empty()
            {
                planner.launch(
                    kernel,
                    (to_u32(h, "width")?.div_ceil(8), 1, 1),
                    (256, 1, 1),
                    0,
                    vec![
                        planner.ptr(&shared.down.codes),
                        planner.ptr(&shared.down.scales),
                        Arg::Ptr(dptr(&buffers.expert_act, stream) + (top_k * inter * 4) as u64),
                        planner.ptr(&buffers.expert_out),
                        planner.ptr(&buffers.expert_weights),
                        planner.ptr(&buffers.router_logits),
                        planner.ptr(&buffers.branch),
                        Arg::U32(h as u32),
                        Arg::U32(top_k as u32),
                        Arg::U32(experts as u32),
                    ],
                    Qwen4ResidentPhase::Experts,
                );
            } else {
                if let Some(shared) = shared_q8 {
                    q8(
                        &mut planner,
                        &shared.down,
                        dptr(&buffers.expert_act, stream) + (top_k * inter * 4) as u64,
                        dptr(&buffers.expert_out, stream) + (top_k * h * 4) as u64,
                        Qwen4ResidentPhase::Experts,
                    )?;
                }
                for (target, geometry, site) in down_sites(
                    dptr(&buffers.expert_act, stream),
                    dptr(&buffers.expert_out, stream),
                    dptr(&buffers.expert_ids, stream),
                ) {
                    corrector.decode(
                        &mut planner,
                        &mut corrections,
                        target,
                        geometry,
                        site,
                        Qwen4ResidentPhase::Experts,
                    )?;
                }
                planner.launch(
                    k_moe_combine,
                    (blocks(h, ELEMENTWISE_THREADS)?, 1, 1),
                    (ELEMENTWISE_THREADS, 1, 1),
                    0,
                    vec![
                        planner.ptr(&buffers.expert_out),
                        planner.ptr(&buffers.expert_weights),
                        planner.ptr(&buffers.router_logits),
                        planner.ptr(&buffers.branch),
                        Arg::I32(h_i),
                        Arg::I32(to_i32(top_k, "top-k")?),
                        Arg::I32(to_i32(experts, "experts")?),
                    ],
                    Qwen4ResidentPhase::MoeGlue,
                );
            }
            if let Some(rb) = &rows_buffers {
                let n = chunk;
                gemv_rows(
                    &mut rows_ops,
                    dptr(&router, stream),
                    dptr(&rb.mixed, stream),
                    h,
                    dptr(&rb.router_logits, stream),
                    experts + 1,
                    h,
                    0,
                    0,
                    experts,
                    n * experts,
                    Qwen4ResidentPhase::Router,
                )?;
                rows_ops.push(RowsOp {
                    function: k_router,
                    grid: Box::new(|m| (per_rows(m, 4), 1, 1)),
                    block: (128, 1, 1),
                    shared: Box::new(|_| 0),
                    args: vec![
                        fixed(Arg::Ptr(dptr(&rb.router_logits, stream))),
                        fixed(Arg::Ptr(dptr(&rb.expert_ids, stream))),
                        fixed(Arg::Ptr(dptr(&rb.expert_weights, stream))),
                        rows_u32(1),
                        fixed(Arg::U32(to_u32(experts, "experts")?)),
                        fixed(Arg::U32(to_u32(top_k, "top-k")?)),
                    ],
                    phase: Qwen4ResidentPhase::Router,
                });
                rows_ops.push(RowsOp {
                    function: k_group_experts,
                    grid: Box::new(|_| (1, 1, 1)),
                    block: (
                        to_u32((experts + 1).next_multiple_of(32), "group threads")?,
                        1,
                        1,
                    ),
                    shared: Box::new(move |m| u32::try_from(m * top_k * 4).unwrap_or(u32::MAX)),
                    args: vec![
                        fixed(Arg::Ptr(dptr(&rb.expert_ids, stream))),
                        rows_u32(1),
                        fixed(Arg::U32(to_u32(top_k, "top-k")?)),
                        fixed(Arg::U32(to_u32(experts, "experts")?)),
                        fixed(Arg::U32(u32::from(shared_q8.is_none()))),
                        RowsArg::Rows(Box::new(move |m| Arg::U32(group_for(m)))),
                        fixed(Arg::Ptr(dptr(&rb.slot_ids, stream))),
                        fixed(Arg::Ptr(dptr(&rb.items, stream))),
                        fixed(Arg::Ptr(dptr(&rb.item_count, stream))),
                    ],
                    phase: Qwen4ResidentPhase::Router,
                });
                let experts_rows = |ops: &mut Vec<RowsOp>,
                                    descriptor: &CudaSlice<u64>,
                                    input: &CudaSlice<f32>,
                                    output: &CudaSlice<f32>,
                                    rows_per_expert: usize,
                                    slot_group: usize,
                                    stride: usize,
                                    k: usize,
                                    table: u32|
                 -> Result<(), BackendError> {
                    let blocks_x =
                        to_u32(rows_per_expert, "rows per expert")?.div_ceil(SALT_V2_STREAM_WARPS);
                    ops.push(RowsOp {
                        function: k_experts_rows,
                        grid: Box::new(move |m| {
                            (blocks_x, u32::try_from(max_items(m)).unwrap_or(u32::MAX), 1)
                        }),
                        block: (SALT_V2_STREAM_WARPS * 32, 1, 1),
                        shared: Box::new(move |_| {
                            SALT_V2_B3_TABLE_BYTES + table * SALT_V2_STREAM_WARPS
                        }),
                        args: vec![
                            fixed(Arg::Ptr(dptr(input, stream))),
                            fixed(Arg::Ptr(dptr(descriptor, stream))),
                            fixed(Arg::Ptr(dptr(&rb.items, stream))),
                            fixed(Arg::Ptr(dptr(&rb.item_count, stream))),
                            fixed(Arg::Ptr(dptr(&rb.slot_ids, stream))),
                            fixed(Arg::Ptr(dptr(output, stream))),
                            fixed(Arg::U32(to_u32(rows_per_expert, "rows per expert")?)),
                            fixed(Arg::U32(to_u32(stacked, "experts")?)),
                            fixed(Arg::U32(to_u32(slot_group, "slot group")?)),
                            fixed(Arg::U32(to_u32(stride, "expert stride")?)),
                            fixed(Arg::U32(to_u32(k, "expert width")?)),
                            fixed(Arg::U32(table)),
                        ],
                        phase: Qwen4ResidentPhase::Experts,
                    });
                    Ok(())
                };
                rotate_rows(
                    &mut rows_ops,
                    rot_experts_in,
                    dptr(&rb.mixed, stream),
                    rot_rows.as_ref().map(|scratch| &scratch.input),
                    1,
                    Qwen4ResidentPhase::Experts,
                )?;
                experts_rows(
                    &mut rows_ops,
                    &gate_up_desc,
                    match (&rot_experts_in, &rot_rows) {
                        (Some(_), Some(scratch)) => &scratch.input,
                        _ => &rb.mixed,
                    },
                    &rb.expert_gate_up,
                    2 * inter,
                    slots,
                    h,
                    h,
                    gate_up_table,
                )?;
                if let Some(shared) = shared_q8 {
                    q8_rows(
                        &mut rows_ops,
                        &shared.gate_up,
                        dptr(&rb.mixed, stream),
                        h,
                        dptr(&rb.expert_gate_up, stream) + (top_k * 2 * inter * 4) as u64,
                        slots * 2 * inter,
                        Qwen4ResidentPhase::Experts,
                    )?;
                }
                for (target, geometry, site) in gate_up_sites(
                    dptr(&rb.mixed, stream),
                    h,
                    dptr(&rb.expert_gate_up, stream),
                    dptr(&rb.expert_ids, stream),
                ) {
                    corrector.rows(
                        stream,
                        &mut rows_ops,
                        &mut corrections,
                        target,
                        geometry,
                        site,
                        Qwen4ResidentPhase::Experts,
                    )?;
                }
                rows_ops.push(RowsOp {
                    function: k_swiglu,
                    grid: elementwise_rows(slots * inter),
                    block: (ELEMENTWISE_THREADS, 1, 1),
                    shared: Box::new(|_| 0),
                    args: vec![
                        fixed(Arg::Ptr(dptr(&rb.expert_gate_up, stream))),
                        fixed(Arg::Ptr(dptr(&rb.expert_act, stream))),
                        rows_u32(slots),
                        fixed(Arg::U32(to_u32(inter, "intermediate")?)),
                    ],
                    phase: Qwen4ResidentPhase::MoeGlue,
                });
                rotate_rows(
                    &mut rows_ops,
                    rot_experts_down,
                    dptr(&rb.expert_act, stream),
                    rot_rows.as_ref().map(|scratch| &scratch.expert_act),
                    slots,
                    Qwen4ResidentPhase::Experts,
                )?;
                experts_rows(
                    &mut rows_ops,
                    &down_desc,
                    match (&rot_experts_down, &rot_rows) {
                        (Some(_), Some(scratch)) => &scratch.expert_act,
                        _ => &rb.expert_act,
                    },
                    &rb.expert_out,
                    h,
                    1,
                    inter,
                    inter,
                    down_table,
                )?;
                if let Some(shared) = shared_q8 {
                    q8_rows(
                        &mut rows_ops,
                        &shared.down,
                        dptr(&rb.expert_act, stream) + (top_k * inter * 4) as u64,
                        slots * inter,
                        dptr(&rb.expert_out, stream) + (top_k * h * 4) as u64,
                        slots * h,
                        Qwen4ResidentPhase::Experts,
                    )?;
                }
                for (target, geometry, site) in down_sites(
                    dptr(&rb.expert_act, stream),
                    dptr(&rb.expert_out, stream),
                    dptr(&rb.expert_ids, stream),
                ) {
                    corrector.rows(
                        stream,
                        &mut rows_ops,
                        &mut corrections,
                        target,
                        geometry,
                        site,
                        Qwen4ResidentPhase::Experts,
                    )?;
                }
                let column_blocks = blocks(h, ELEMENTWISE_THREADS)?;
                rows_ops.push(RowsOp {
                    function: k_moe_combine_rows,
                    grid: Box::new(move |m| (column_blocks, per_rows(m, 1), 1)),
                    block: (ELEMENTWISE_THREADS, 1, 1),
                    shared: Box::new(|_| 0),
                    args: vec![
                        fixed(Arg::Ptr(dptr(&rb.expert_out, stream))),
                        fixed(Arg::Ptr(dptr(&rb.expert_weights, stream))),
                        fixed(Arg::Ptr(
                            dptr(&rb.router_logits, stream) + (n * experts * 4) as u64,
                        )),
                        fixed(Arg::Ptr(dptr(&rb.branch, stream))),
                        fixed(Arg::I32(h_i)),
                        fixed(Arg::I32(to_i32(top_k, "top-k")?)),
                    ],
                    phase: Qwen4ResidentPhase::MoeGlue,
                });
            }
            gemvs.push(router);
            descriptors.extend([gate_up_desc, down_desc]);
            tensors.extend([
                Arc::clone(&layer.experts_gate_up),
                Arc::clone(&layer.experts_down),
            ]);
            if let Some(shared) = shared_q8 {
                q8_tensors.extend([Arc::clone(&shared.gate_up), Arc::clone(&shared.down)]);
            }

            if let Some(capture) = &buffers.capture {
                inject(&mut planner, &buffers, hc_states[current])?;
                planner.ops.push(Op::Copy {
                    dst: dptr(capture, stream) + (index * ch * 4) as u64,
                    src: hc_states[current],
                    bytes: ch * 4,
                });
            }
            corrections.finish()?;
            layer_states.push(LayerState {
                _gemvs: gemvs,
                _params: params,
                _descriptors: descriptors,
                _tensors: tensors,
                _q8: q8_tensors,
                _states: states,
                _kv: kv_allocations,
            });
        }
        let body = std::mem::take(&mut planner.ops);

        // Head: the last MoE's update, the final mixer, lm_head, argmax.
        let (down, up, norm) = hyper_weights(&spec.final_mixer, "final mixer")?;
        if spec.final_mixer.inject.is_some() {
            return Err(invalid("the final mixer must have no inject weights"));
        }
        // The capture plan already applied the last update.
        hyper(
            &mut planner,
            &buffers,
            hc_states[current],
            hc_states[1 - current],
            i32::from(fused_inject),
            &norm,
            &down,
            &up,
            r,
        )?;
        let lm_head = upload_bf16(&[(spec.lm_head, spec.vocab * h)], "lm_head")?;
        gemv(
            &mut planner,
            &lm_head,
            dptr(&buffers.mixed, stream),
            dptr(&buffers.logits, stream),
            spec.vocab,
            h,
            0,
            0,
            Qwen4ResidentPhase::Head,
        )?;
        planner.launch(
            k_argmax_partial,
            (ARGMAX_BLOCKS, 1, 1),
            (ARGMAX_THREADS, 1, 1),
            0,
            vec![
                planner.ptr(&buffers.logits),
                Arg::I32(to_i32(spec.vocab, "vocab")?),
                planner.ptr(&buffers.argmax_value),
                planner.ptr(&buffers.argmax_index),
            ],
            Qwen4ResidentPhase::Argmax,
        );
        planner.launch(
            k_argmax_final,
            (1, 1, 1),
            (32, 1, 1),
            0,
            vec![
                planner.ptr(&buffers.argmax_value),
                planner.ptr(&buffers.argmax_index),
                Arg::I32(ARGMAX_BLOCKS as i32),
                planner.ptr(&buffers.token),
            ],
            Qwen4ResidentPhase::Argmax,
        );
        let head = std::mem::take(&mut planner.ops);
        let screen = if matches!(
            std::env::var("TRITIUM_QWEN4_SCREEN").as_deref(),
            Ok("1" | "tight" | "parallel" | "once" | "dp4a")
        ) {
            if h != 2048 || spec.vocab != 248320 {
                return Err(invalid("screen requires Qwen4-35B-A3B head"));
            }
            Some(screen::Screen::new(
                stream,
                &mut kernels,
                &head,
                &lm_head,
                &buffers,
            )?)
        } else {
            None
        };
        let long_verify = qsa.is_some()
            && (spec.max_context <= 8192
                || (spec.max_context <= 32768
                    && std::env::var_os("TRITIUM_QWEN4_MTP_WINDOW").is_some()))
            && !packed
            && std::env::var("TRITIUM_QWEN4_VERIFY_QSA").as_deref() == Ok("1");
        let verification = if let Some(rb) = &rows_buffers
            && (qsa.is_none() || long_verify)
            && std::env::var_os("TRITIUM_QWEN4_VERIFY").as_deref()
                == Some(std::ffi::OsStr::new("1"))
        {
            let mut mix = Vec::new();
            hyper_rows(&mut mix, rb, &norm, true, &down, &up, r)?;
            let n = verify::MAX_ROWS.min(chunk);
            let logits = zeros(n * spec.vocab, "allocate Qwen4 verification logits")?;
            let mut projection = Vec::new();
            gemv_rows(
                &mut projection,
                dptr(&lm_head, stream),
                dptr(&rb.mixed, stream),
                h,
                dptr(&logits, stream),
                spec.vocab,
                h,
                0,
                0,
                spec.vocab,
                0,
                Qwen4ResidentPhase::Head,
            )?;
            replay.allocate(stream, rb, conv_width, value_heads, n)?;
            // Completed blocks are append-only and future entries are ignored.
            // The open block tail, in contrast, is overwritten by a proposal.
            let mut spans = resettable.clone();
            if long_verify {
                for layer in &layer_states {
                    if !layer._kv.is_empty() {
                        let [_, tail] = layer._states.as_slice() else {
                            return Err(invalid("missing index tail"));
                        };
                        spans.push((dptr(tail, stream), tail.len() * 4));
                    }
                }
            }
            Some(verify::Verification::new(
                stream,
                &spans,
                logits,
                (mix, projection),
                replay,
                k_argmax_partial,
                k_argmax_final,
            )?)
        } else {
            None
        };
        // KV caches need no reset (positions overwrite them); DeltaNet and PLE
        // states were registered above.

        let dma = if host_kv && std::env::var("TRITIUM_QWEN4_HOST_DMA").as_deref() == Ok("1") {
            let bytes = [kw, vw].map(|w| kv_width / 32 * w * 2);
            let alloc = |b: usize| {
                stream
                    .alloc_zeros::<u16>(chunk * b / 2)
                    .map_err(|e| driver_err("DMA append scratch", &e))
            };
            Some(AppendDma {
                prep: k_attn_prep_rows,
                rows: [alloc(bytes[0])?, alloc(bytes[1])?],
                bytes,
            })
        } else {
            None
        };
        let mut resident = Qwen4Resident {
            #[cfg(feature = "qsa-half")]
            feedback: None,
            reclaim: reserve.is_some()
                && std::env::var("TRITIUM_QWEN4_RECLAIM").as_deref() == Ok("1"),
            backed_until: if reserve.is_some() {
                0
            } else {
                spec.max_context
            },
            draft: None,
            draft_profile: h == 2048
                && c == 4
                && r == 256
                && spec.vocab == 248320
                && (spec.max_context == 2048 || long_verify)
                && spec.layers.len() == 40
                && spec.attention_heads == 16
                && spec.attention_kv_heads == 2
                && spec.attention_head_dim == 256
                && spec.attention_rotary_dim == 64
                && spec.rope_theta == 10_000_000.0
                && spec.rms_norm_eps == 1e-6
                && top_k == 8
                && inter == 512
                && experts == 256
                && ple_dim == 2048
                && (qsa.is_none() || long_verify),
            stream: Arc::clone(stream),
            _kernels: kernels,
            _layers: layer_states,
            _final: vec![down, up, lm_head],
            _final_params: vec![norm],
            _ple: ple_gemvs,
            _ple_params: {
                let mut all = ple_params;
                all.extend(ple_conv_state);
                all
            },
            _rotation: rot_buffers.into_iter().chain(rot_rows).collect(),
            qsa_shape: qsa.map(|s| (s.head_dim, s.compress_ratio, s.budget)),
            _qsa: qsa_buffers.map_or_else(Vec::new, |(decode, prefill)| {
                let mut all = vec![decode];
                all.extend(prefill);
                all
            }),
            buffers,
            resettable,
            verification,
            body,
            head,
            screen,
            prefill: rows_buffers.map(|buffers| Prefill {
                buffers,
                ops: rows_ops,
                transfer,
                dma,
                capacity: chunk,
                chunk,
                cached: None,
            }),
            _lowrank: corrector,
            body_graph: None,
            head_graph: None,
            use_graph: true,
            hidden: h,
            hc_count: c,
            vocab: spec.vocab,
            layers: spec.layers.len(),
            ple_dim,
            max_context: spec.max_context,
            position: 0,
        };
        resident.reset()?;
        eprintln!(
            "Qwen4 Oxide resident active; uniform expert layers {}/{}",
            spec.layers
                .iter()
                .filter(
                    |layer| uniform_b3(&layer.experts_gate_up) && uniform_b3(&layer.experts_down)
                )
                .count(),
            spec.layers.len()
        );
        Ok(resident)
    }
}

impl Qwen4Resident {
    /// Tokens consumed since the last reset.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Positions allocated.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// Vocabulary.
    #[must_use]
    pub const fn vocab(&self) -> usize {
        self.vocab
    }

    /// Kernel launches (and copies) in one full step.
    #[must_use]
    pub fn launches_per_step(&self) -> usize {
        self.body.len() + self.head.len()
    }

    /// Replay the step as captured CUDA graphs (the default) or launch it eagerly.
    pub fn set_graphs(&mut self, enabled: bool) {
        self.use_graph = enabled;
    }

    /// Start a new sequence: zero the DeltaNet and PLE states, rewind to 0.
    ///
    /// # Errors
    /// A driver failure.
    pub fn reset(&mut self) -> Result<(), BackendError> {
        if let Some(draft) = self.draft.as_mut() {
            draft.position = 0;
        }
        if let Some(v) = &mut self.verification {
            v.saved = None;
        }
        for &(pointer, bytes) in &self.resettable {
            // SAFETY: each entry is an executor-owned device buffer of `bytes`.
            #[allow(unsafe_code)]
            unsafe { result::memset_d8_async(pointer, 0, bytes, self.stream.cu_stream()) }
                .map_err(|error| driver_err("reset Qwen4 resident state", &error))?;
        }
        self.position = 0;
        if self.reclaim {
            self.trim_kv(0)?;
        }
        Ok(())
    }

    fn upload_inputs(
        &mut self,
        embedding: &[f32],
        ple: Option<&[f32]>,
    ) -> Result<(), BackendError> {
        if embedding.len() != self.hidden {
            return Err(invalid(format!(
                "Qwen4 embedding row has {} values, expected {}",
                embedding.len(),
                self.hidden
            )));
        }
        match (ple, self.ple_dim) {
            (None, 0) => {}
            (Some(rows), dim) if dim != 0 && rows.len() == dim => {}
            _ => {
                return Err(invalid(format!(
                    "Qwen4 PLE rows must be given exactly when the model has a PLE block ({} wide)",
                    self.ple_dim
                )));
            }
        }
        if self.position >= self.max_context {
            return Err(invalid(format!(
                "resident Qwen4 context of {} is full",
                self.max_context
            )));
        }
        self.ensure_kv(self.position + 1)?;
        let ctrl = [to_i32(self.position, "position")?, 0, 0, 0];
        self.stream
            .memcpy_htod(&ctrl, &mut self.buffers.ctrl)
            .map_err(|error| driver_err("upload Qwen4 ctrl", &error))?;
        let mut input = Vec::with_capacity(self.hidden + self.ple_dim);
        input.extend_from_slice(embedding);
        if let Some(rows) = ple {
            input.extend_from_slice(rows);
        }
        self.stream
            .memcpy_htod(&input, &mut self.buffers.input)
            .map_err(|error| driver_err("upload Qwen4 step input", &error))
    }

    fn capture_graph(&self, ops: &[Op]) -> Result<SendGraph, BackendError> {
        self.stream
            .synchronize()
            .map_err(|error| driver_err("Qwen4 pre-capture sync", &error))?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|error| driver_err("Qwen4 begin capture", &error))?;
        let raw = self.stream.cu_stream();
        capture_body(&self.stream, || {
            for op in ops {
                op.run(raw)?;
            }
            Ok(())
        })?;
        let graph = self
            .stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .map_err(|error| driver_err("Qwen4 end capture", &error))?
            .ok_or_else(|| BackendError::Backend("Qwen4 graph capture produced no graph".into()))?;
        Ok(SendGraph(graph))
    }

    /// Prepare the graphs that otherwise stall the first request. Capture and
    /// upload only: no artificial prompt or state transitions.
    #[doc(hidden)]
    pub fn prepare_serving_graphs(&mut self) -> Result<(), BackendError> {
        if self.position != 0
            || self
                .verification
                .as_ref()
                .is_some_and(|v| v.saved.is_some())
        {
            return Err(invalid(
                "serving preparation requires a fresh Qwen4 sequence",
            ));
        }
        if self.use_graph {
            if self.body_graph.is_none() {
                self.body_graph = Some(self.capture_graph(&self.body)?);
            }
            if self.head_graph.is_none() {
                self.head_graph = Some(self.capture_graph(&self.head)?);
            }
            for graph in self.body_graph.iter().chain(&self.head_graph) {
                graph
                    .upload()
                    .map_err(|e| driver_err("upload Qwen4 decode graph", &e))?;
            }
        }
        if self.draft.is_some() {
            self.prepare_verification()?;
            self.prepare_draft()?;
        }
        self.stream
            .synchronize()
            .map_err(|e| driver_err("prepare Qwen4 serving", &e))
    }

    fn run_body(&mut self) -> Result<(), BackendError> {
        if self.use_graph {
            if self.body_graph.is_none() {
                self.body_graph = Some(self.capture_graph(&self.body)?);
            }
            if let Some(graph) = &self.body_graph {
                graph
                    .launch()
                    .map_err(|error| driver_err("Qwen4 body graph launch", &error))?;
            }
        } else {
            let raw = self.stream.cu_stream();
            for op in &self.body {
                op.run(raw)?;
            }
        }
        Ok(())
    }

    fn run_head(&mut self) -> Result<(), BackendError> {
        if self.use_graph {
            if self.head_graph.is_none() {
                self.head_graph = Some(self.capture_graph(&self.head)?);
            }
            if let Some(graph) = &self.head_graph {
                graph
                    .launch()
                    .map_err(|error| driver_err("Qwen4 head graph launch", &error))?;
            }
        } else {
            let raw = self.stream.cu_stream();
            for op in &self.head {
                op.run(raw)?;
            }
        }
        Ok(())
    }

    /// Whether prompts can be fed in batched chunks ([`Self::feed_rows`] runs them
    /// token by token otherwise).
    #[must_use]
    pub const fn batched_prefill(&self) -> bool {
        self.prefill.is_some()
    }

    /// Tokens per batched prefill chunk, clamped to `1..=`[`QWEN4_PREFILL_CHUNK`]
    /// (and the context); smaller chunks exercise the chunk boundaries in tests.
    pub fn set_prefill_chunk(&mut self, tokens: usize) {
        if let Some(prefill) = &mut self.prefill {
            prefill.chunk = tokens.clamp(1, prefill.capacity);
        }
    }

    /// Consume `count` prompt tokens without the language head, as `count`
    /// [`Self::feed`] calls would: `embeddings` is `[count, H]`, `ple` the
    /// `[count, E]` gathered PLE rows when the model has a PLE block.
    ///
    /// Runs in chunks of row-batched kernels whose every row is the decode
    /// step's arithmetic on that token, so the states, caches and every later
    /// logit are bit-identical to token-by-token feeding.
    ///
    /// # Errors
    /// Rejects malformed inputs or a context overflow; a driver failure.
    pub fn feed_rows(
        &mut self,
        embeddings: &[f32],
        ple: Option<&[f32]>,
    ) -> Result<(), BackendError> {
        let h = self.hidden;
        let e = self.ple_dim;
        if !embeddings.len().is_multiple_of(h) {
            return Err(invalid("Qwen4 prefill embeddings are not whole rows"));
        }
        let count = embeddings.len() / h;
        match (ple, e) {
            (None, 0) => {}
            (Some(rows), dim) if dim != 0 && rows.len() == count * dim => {}
            _ => {
                return Err(invalid(
                    "Qwen4 prefill PLE rows must be given exactly when the model has a PLE block",
                ));
            }
        }
        if self.position + count > self.max_context {
            return Err(invalid(format!(
                "resident Qwen4 context of {} is full",
                self.max_context
            )));
        }
        if self.prefill.is_none() {
            for t in 0..count {
                self.feed(
                    &embeddings[t * h..(t + 1) * h],
                    ple.map(|rows| &rows[t * e..(t + 1) * e]),
                )?;
            }
            return Ok(());
        }
        self.rows_chunks(embeddings, ple, false).map(|_| ())
    }

    /// The chunk loop of [`Self::feed_rows`] on validated inputs; with `profile`,
    /// the last chunk's per-phase device times.
    fn rows_chunks(
        &mut self,
        embeddings: &[f32],
        ple: Option<&[f32]>,
        profile: bool,
    ) -> Result<Option<Qwen4ResidentProfile>, BackendError> {
        let h = self.hidden;
        let e = self.ple_dim;
        let count = embeddings.len() / h;
        if !embeddings.len().is_multiple_of(h) || ple.map_or(0, <[f32]>::len) != count * e {
            return Err(invalid("invalid prefill row geometry"));
        }
        self.ensure_kv(self.position + count)?;
        let chunk = self
            .prefill
            .as_ref()
            .map(|prefill| prefill.chunk)
            .ok_or_else(|| invalid("Qwen4 resident has no batched prefill"))?;
        let mut timings = None;
        let mut start = 0;
        while start < count {
            let m = chunk.min(count - start);
            let mut input = Vec::with_capacity(m * (h + e));
            let mut ctrl = Vec::with_capacity(4 * m);
            for t in start..start + m {
                input.extend_from_slice(&embeddings[t * h..(t + 1) * h]);
                if let Some(rows) = ple {
                    input.extend_from_slice(&rows[t * e..(t + 1) * e]);
                }
                ctrl.extend([to_i32(self.position + t - start, "position")?, 0, 0, 0]);
            }
            let Some(prefill) = self.prefill.as_mut() else {
                return Err(invalid("Qwen4 resident has no batched prefill"));
            };
            self.stream
                .memcpy_htod(&input, &mut prefill.buffers.input.slice_mut(..input.len()))
                .map_err(|error| driver_err("upload Qwen4 prefill input", &error))?;
            self.stream
                .memcpy_htod(&ctrl, &mut prefill.buffers.ctrl.slice_mut(..ctrl.len()))
                .map_err(|error| driver_err("upload Qwen4 prefill ctrl", &error))?;
            if prefill.cached.as_ref().is_none_or(|(rows, _)| *rows != m) {
                let ops = prefill.ops.iter().map(|op| op.instantiate(m)).collect();
                prefill.cached = Some((m, ops));
            }
            if let Some((_, ops)) = &prefill.cached {
                if profile {
                    timings = Some(time_ops(&self.stream, ops.iter())?);
                } else {
                    let dma;
                    let ops = if let Some(append) = &prefill.dma {
                        dma = append.redirect(ops, &self.stream, self.position, m)?;
                        &dma
                    } else {
                        ops
                    };
                    if let Some(plan) = &prefill.transfer
                        && m > 1
                    {
                        run_overlapped(ops, &self.stream, plan)?;
                    } else {
                        let raw = self.stream.cu_stream();
                        for op in ops {
                            op.run(raw)?;
                        }
                    }
                }
            }
            self.position += m;
            start += m;
        }
        Ok(timings)
    }

    /// Consume one token without the language head (a prompt token whose logits
    /// are not needed).
    ///
    /// `embedding` is the token's `[H]` embedding row; `ple` its gathered `[E]`
    /// PLE rows when the model has a PLE block.
    ///
    /// # Errors
    /// Rejects malformed inputs or a full context; a driver failure.
    pub fn feed(&mut self, embedding: &[f32], ple: Option<&[f32]>) -> Result<(), BackendError> {
        self.upload_inputs(embedding, ple)?;
        self.run_body()?;
        self.position += 1;
        Ok(())
    }

    /// Consume one token and return the greedy next token.
    ///
    /// # Errors
    /// As [`Self::feed`].
    pub fn step(&mut self, embedding: &[f32], ple: Option<&[f32]>) -> Result<u32, BackendError> {
        self.upload_inputs(embedding, ple)?;
        self.run_body()?;
        if let Some(screen) = &self.screen {
            if self.use_graph && screen.graph.is_none() {
                let graph = self.capture_graph(&screen.ops)?;
                self.screen.as_mut().unwrap().graph = Some(graph);
            }
            let screen = self.screen.as_ref().unwrap();
            if self.use_graph {
                screen
                    .graph
                    .as_ref()
                    .unwrap()
                    .launch()
                    .map_err(|e| driver_err("screened Qwen4 head", &e))?;
            } else {
                for op in &screen.ops {
                    op.run(self.stream.cu_stream())?;
                }
            }
        } else {
            self.run_head()?;
        }
        self.position += 1;
        let mut token = [0u32; 1];
        self.stream
            .memcpy_dtoh(&self.buffers.token, &mut token)
            .map_err(|error| driver_err("read Qwen4 token", &error))?;
        Ok(token[0])
    }

    /// Diagnostic count after a screened greedy step. Synchronizes the stream.
    /// # Errors
    /// Requires screening and a readable device buffer.
    #[doc(hidden)]
    pub fn refined_rows(&self) -> Result<usize, BackendError> {
        if self.screen.is_none() {
            return Err(invalid("screen inactive"));
        }
        let logits = self
            .stream
            .clone_dtoh(&self.buffers.logits)
            .map_err(|e| driver_err("read screened logits", &e))?;
        Ok(logits.iter().filter(|&&x| x != f32::NEG_INFINITY).count())
    }

    /// Consume one token and return its full logits row.
    ///
    /// # Errors
    /// As [`Self::feed`].
    pub fn step_logits(
        &mut self,
        embedding: &[f32],
        ple: Option<&[f32]>,
    ) -> Result<Vec<f32>, BackendError> {
        self.upload_inputs(embedding, ple)?;
        self.run_body()?;
        self.run_head()?;
        self.position += 1;
        let mut logits = vec![0.0f32; self.vocab];
        self.stream
            .memcpy_dtoh(&self.buffers.logits, &mut logits)
            .map_err(|error| driver_err("read Qwen4 logits", &error))?;
        Ok(logits)
    }

    /// The hyper-connection state after every layer for the latest token,
    /// `[layers, C * H]`, when built with `capture_layers`.
    ///
    /// # Errors
    /// When capture is off; a driver failure.
    pub fn captured_layers(&self) -> Result<Vec<f32>, BackendError> {
        let capture = self
            .buffers
            .capture
            .as_ref()
            .ok_or_else(|| invalid("Qwen4 resident was built without layer capture"))?;
        let mut out = vec![0.0f32; self.layers * self.hc_count * self.hidden];
        self.stream
            .memcpy_dtoh(capture, &mut out)
            .map_err(|error| driver_err("read Qwen4 layer capture", &error))?;
        Ok(out)
    }

    /// Run one full step eagerly with a timing event around every launch and
    /// return the device time per phase in milliseconds, plus the total. The
    /// step's state update is real: it consumes the token like [`Self::step`].
    ///
    /// # Errors
    /// As [`Self::feed`].
    pub fn profile_step(
        &mut self,
        embedding: &[f32],
        ple: Option<&[f32]>,
    ) -> Result<Qwen4ResidentProfile, BackendError> {
        self.upload_inputs(embedding, ple)?;
        let profile = time_ops(&self.stream, self.body.iter().chain(&self.head))?;
        self.position += 1;
        Ok(profile)
    }

    /// Feed `count <= chunk` prompt tokens as one batched prefill chunk (see
    /// [`Self::feed_rows`]) with a timing event around every launch, and return
    /// the device time per phase in milliseconds, plus the total.
    ///
    /// # Errors
    /// No batched prefill, more tokens than a chunk, or as [`Self::feed_rows`].
    pub fn profile_feed_rows(
        &mut self,
        embeddings: &[f32],
        ple: Option<&[f32]>,
    ) -> Result<Qwen4ResidentProfile, BackendError> {
        let chunk = self
            .prefill
            .as_ref()
            .map(|prefill| prefill.chunk)
            .ok_or_else(|| invalid("Qwen4 resident has no batched prefill"))?;
        if embeddings.len() > chunk * self.hidden {
            return Err(invalid("Qwen4 prefill profile takes at most one chunk"));
        }
        self.rows_chunks(embeddings, ple, true)?
            .ok_or_else(|| invalid("Qwen4 prefill profile ran no chunk"))
    }
}

/// Run `ops` eagerly with a timing event after every launch; the device time per
/// phase in milliseconds, plus the total.
fn time_ops<'a>(
    stream: &Arc<CudaStream>,
    ops: impl Iterator<Item = &'a Op>,
) -> Result<Qwen4ResidentProfile, BackendError> {
    let context = stream.context();
    let timing = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
    let raw = stream.cu_stream();
    let mut events = Vec::new();
    let first = context
        .new_event(timing)
        .map_err(|error| driver_err("Qwen4 profile event", &error))?;
    first
        .record(stream)
        .map_err(|error| driver_err("Qwen4 profile record", &error))?;
    for op in ops {
        op.run(raw)?;
        let event = context
            .new_event(timing)
            .map_err(|error| driver_err("Qwen4 profile event", &error))?;
        event
            .record(stream)
            .map_err(|error| driver_err("Qwen4 profile record", &error))?;
        events.push((op.phase(), event));
    }
    stream
        .synchronize()
        .map_err(|error| driver_err("Qwen4 profile sync", &error))?;
    let mut phases: Vec<(Qwen4ResidentPhase, f64, usize)> = Vec::new();
    let mut previous = &first;
    for (phase, event) in &events {
        let ms = f64::from(
            previous
                .elapsed_ms(event)
                .map_err(|error| driver_err("Qwen4 profile elapsed", &error))?,
        );
        match phases.iter_mut().find(|(known, _, _)| known == phase) {
            Some(entry) => {
                entry.1 += ms;
                entry.2 += 1;
            }
            None => phases.push((*phase, ms, 1)),
        }
        previous = event;
    }
    let total = f64::from(
        first
            .elapsed_ms(previous)
            .map_err(|error| driver_err("Qwen4 profile elapsed", &error))?,
    );
    phases.sort_by_key(|entry| entry.0);
    Ok((phases, total))
}

#[cfg(feature = "qsa-half")]
impl Qwen4Resident {
    /// Replay teacher-forced rows with one upload and one result transfer.
    /// The caller supplies embeddings and PLE rows in sequence order.
    ///
    /// # Errors
    /// Returns an error for invalid shapes, provisional state or device failures.
    pub fn replay_rows(
        &mut self,
        embeddings: &[f32],
        ple: &[f32],
    ) -> Result<Vec<u32>, BackendError> {
        let n = embeddings.len() / self.hidden;
        if n == 0
            || n > 2048
            || n > self.max_context - self.position
            || embeddings.len() != n * self.hidden
            || ple.len() != n * self.ple_dim
            || self.screen.is_some()
            || self
                .verification
                .as_ref()
                .is_some_and(|v| v.saved.is_some())
        {
            return Err(invalid("invalid Qwen4 replay batch"));
        }
        let width = self.hidden + self.ple_dim;
        let mut rows = Vec::with_capacity(n * (4 + width));
        for i in 0..n {
            rows.extend([f32::from_bits((self.position + i) as u32), 0., 0., 0.]);
            rows.extend_from_slice(&embeddings[i * self.hidden..(i + 1) * self.hidden]);
            rows.extend_from_slice(&ple[i * self.ple_dim..(i + 1) * self.ple_dim]);
        }
        self.ensure_kv(self.position + n)?;
        let data = self
            .stream
            .clone_htod(&rows)
            .map_err(|e| driver_err("replay inputs", &e))?;
        let tokens = self
            .stream
            .alloc_zeros::<u32>(n)
            .map_err(|e| driver_err("replay outputs", &e))?;
        let raw = self.stream.cu_stream();
        for i in 0..n {
            let src = dptr(&data, &self.stream) + (i * (width + 4) * 4) as u64;
            Op::Copy {
                src,
                dst: dptr(&self.buffers.ctrl, &self.stream),
                bytes: 16,
            }
            .run(raw)?;
            Op::Copy {
                src: src + 16,
                dst: dptr(&self.buffers.input, &self.stream),
                bytes: width * 4,
            }
            .run(raw)?;
            self.run_body()?;
            self.run_head()?;
            Op::Copy {
                src: dptr(&self.buffers.token, &self.stream),
                dst: dptr(&tokens, &self.stream) + (4 * i) as u64,
                bytes: 4,
            }
            .run(raw)?;
            self.position += 1;
        }
        self.stream
            .clone_dtoh(&tokens)
            .map_err(|e| driver_err("replay token ids", &e))
    }
}
