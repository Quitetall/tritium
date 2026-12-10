//! Low-rank corrections in the resident executor: `y = W_hat x + U (V x)`, the
//! `lowrank-correction` checkpoint extension.
//!
//! A corrected projection gets two small launches right after it, before anything
//! reads its output: `q4r_lowrank_down_rows` (`t = V x`, a warp per rank component)
//! and `q4r_lowrank_up_rows` (`y += U t`, a thread per output row). A routed-expert
//! correction is a stacked `[experts, rows, r]` / `[experts, r, cols]` pair indexed
//! by the slot's routed expert id; the shared expert's corrections are plain
//! projections into its slot. Each decode launch is the batched prefill launch
//! instantiated for one token, so decode and prefill are bit-identical.

use std::sync::Arc;

use super::*;

/// Kernel names in `QWEN4_RESIDENT_PTX`.
pub(super) const LOWRANK_DOWN_KERNEL: &str = "q4r_lowrank_down_rows";
pub(super) const LOWRANK_UP_KERNEL: &str = "q4r_lowrank_up_rows";

/// Largest correction rank the executor runs.
pub const QWEN4_RESIDENT_LOWRANK_MAX_RANK: usize = 256;

/// The projection of a layer a correction adds to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Qwen4LowRankTarget {
    /// DeltaNet `in_proj_qkv` `[conv_width, H]`.
    DeltaNetQkv,
    /// DeltaNet `in_proj_z` `[value_width, H]`.
    DeltaNetZ,
    /// DeltaNet `out_proj` `[H, value_width]`.
    DeltaNetOut,
    /// Attention `q_proj` `[2 * heads * head_dim, H]`.
    AttentionQ,
    /// Attention `k_proj` `[kv_heads * head_dim, H]`.
    AttentionK,
    /// Attention `v_proj` `[kv_heads * head_dim, H]`.
    AttentionV,
    /// Attention `o_proj` `[H, heads * head_dim]`.
    AttentionO,
    /// Shared expert `gate_proj` `[I, H]`.
    SharedGate,
    /// Shared expert `up_proj` `[I, H]`.
    SharedUp,
    /// Shared expert `down_proj` `[H, I]`.
    SharedDown,
    /// Routed experts' `gate_up_proj`, per expert `[2 * I, H]`.
    ExpertsGateUp,
    /// Routed experts' `down_proj`, per expert `[H, I]`.
    ExpertsDown,
}

/// A rank-`r` correction resident on the device: bf16 `U [experts, rows, r]` and
/// `V [experts, r, columns]` (`experts` is 1 for a plain projection). Built by
/// [`CudaBackend::upload_qwen4_lowrank`].
pub struct Qwen4LowRankResidentTensor {
    u: CudaSlice<u16>,
    v: CudaSlice<u16>,
    experts: usize,
    rows: usize,
    columns: usize,
    rank: usize,
}

impl core::fmt::Debug for Qwen4LowRankResidentTensor {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Qwen4LowRankResidentTensor")
            .field("experts", &self.experts)
            .field("rows", &self.rows)
            .field("columns", &self.columns)
            .field("rank", &self.rank)
            .finish_non_exhaustive()
    }
}

impl Qwen4LowRankResidentTensor {
    /// Stacked experts (1 for a plain projection).
    #[must_use]
    pub const fn experts(&self) -> usize {
        self.experts
    }

    /// Output rows per expert.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input columns.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Device bytes held: both bf16 factors.
    #[must_use]
    pub const fn device_bytes(&self) -> usize {
        2 * self.experts * self.rank * (self.rows + self.columns)
    }
}

/// One correction of a resident layer.
#[derive(Debug, Clone)]
pub struct Qwen4ResidentCorrection {
    /// The projection it adds to.
    pub target: Qwen4LowRankTarget,
    /// Its factors.
    pub tensor: Arc<Qwen4LowRankResidentTensor>,
}

impl CudaBackend {
    /// Upload a low-rank correction: `u` bf16 bits `[experts, rows, rank]`, `v`
    /// bf16 bits `[experts, rank, columns]`.
    ///
    /// # Errors
    /// A zero dimension, a rank above [`QWEN4_RESIDENT_LOWRANK_MAX_RANK`], sizes beyond the
    /// i32 kernel ABI, factor lengths that disagree with the shape, or a device
    /// allocation failure.
    pub fn upload_qwen4_lowrank(
        &self,
        experts: usize,
        rows: usize,
        columns: usize,
        rank: usize,
        u: &[u16],
        v: &[u16],
    ) -> Result<Qwen4LowRankResidentTensor, BackendError> {
        if experts == 0
            || rows == 0
            || columns == 0
            || !(1..=QWEN4_RESIDENT_LOWRANK_MAX_RANK).contains(&rank)
            || i32::try_from(experts * rank * rows.max(columns)).is_err()
            || u.len() != experts * rows * rank
            || v.len() != experts * rank * columns
        {
            return Err(invalid(format!(
                "low-rank correction {experts}x{rows}x{columns} rank {rank}: {} U / {} V \
                 values do not fit",
                u.len(),
                v.len()
            )));
        }
        Ok(Qwen4LowRankResidentTensor {
            u: self
                .stream
                .clone_htod(u)
                .map_err(|error| alloc_or_backend("upload low-rank U", &error, u.len() * 2))?,
            v: self
                .stream
                .clone_htod(v)
                .map_err(|error| alloc_or_backend("upload low-rank V", &error, v.len() * 2))?,
            experts,
            rows,
            columns,
            rank,
        })
    }
}

/// Where one correction reads `x` and adds into `y`, per token and slot:
/// `x + token * x_token + slot * x_slot` (likewise `y`); `ids` (0 for none) holds
/// the slot's expert, `ids_token` ids per token.
#[derive(Clone, Copy, Debug)]
pub(super) struct Site {
    pub(super) x: sys::CUdeviceptr,
    pub(super) x_token: usize,
    pub(super) x_slot: usize,
    pub(super) y: sys::CUdeviceptr,
    pub(super) y_token: usize,
    pub(super) y_slot: usize,
    pub(super) ids: sys::CUdeviceptr,
    pub(super) ids_token: usize,
    pub(super) slots: usize,
}

impl Site {
    /// A plain projection: `[m, columns]` rows in, `[m, rows]` rows out.
    pub(super) const fn linear(
        x: sys::CUdeviceptr,
        x_token: usize,
        y: sys::CUdeviceptr,
        y_token: usize,
    ) -> Self {
        Self {
            x,
            x_token,
            x_slot: 0,
            y,
            y_token,
            y_slot: 0,
            ids: 0,
            ids_token: 0,
            slots: 1,
        }
    }
}

/// The corrections of one layer; each must be applied.
pub(super) struct LayerCorrections<'s> {
    list: &'s [Qwen4ResidentCorrection],
    used: Vec<bool>,
    layer: usize,
}

impl<'s> LayerCorrections<'s> {
    /// # Errors
    /// Two corrections of one target.
    pub(super) fn new(
        list: &'s [Qwen4ResidentCorrection],
        layer: usize,
    ) -> Result<Self, BackendError> {
        for (index, correction) in list.iter().enumerate() {
            if list[..index]
                .iter()
                .any(|other| other.target == correction.target)
            {
                return Err(invalid(format!(
                    "resident Qwen4 layer {layer} has two {:?} corrections",
                    correction.target
                )));
            }
        }
        Ok(Self {
            list,
            used: vec![false; list.len()],
            layer,
        })
    }

    fn take(&mut self, target: Qwen4LowRankTarget) -> Option<&'s Arc<Qwen4LowRankResidentTensor>> {
        let index = self.list.iter().position(|item| item.target == target)?;
        self.used[index] = true;
        Some(&self.list[index].tensor)
    }

    /// # Errors
    /// A correction no projection of this layer took (a target of the other mixer
    /// kind).
    pub(super) fn finish(&self) -> Result<(), BackendError> {
        match self.used.iter().position(|used| !used) {
            Some(index) => Err(invalid(format!(
                "resident Qwen4 layer {} has no projection for its {:?} correction",
                self.layer, self.list[index].target
            ))),
            None => Ok(()),
        }
    }
}

/// The correction kernels, the `t` scratch they share, and every applied tensor.
pub(super) struct LowRank {
    down: sys::CUfunction,
    up: sys::CUfunction,
    /// `[top_k * max_rank]` for decode.
    scratch: Option<CudaSlice<f32>>,
    /// `[chunk * top_k * max_rank]` for the batched prefill.
    rows_scratch: Option<CudaSlice<f32>>,
    held: Vec<Arc<Qwen4LowRankResidentTensor>>,
}

impl LowRank {
    /// Scratch for the largest correction of `layers` (none when there are none).
    ///
    /// # Errors
    /// A device allocation failure.
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        down: sys::CUfunction,
        up: sys::CUfunction,
        layers: &[Qwen4ResidentLayerSpec<'_>],
        top_k: usize,
        chunk: Option<usize>,
    ) -> Result<Self, BackendError> {
        let width = layers
            .iter()
            .flat_map(|layer| &layer.lowrank_corrections)
            .map(|item| match item.target {
                Qwen4LowRankTarget::ExpertsGateUp | Qwen4LowRankTarget::ExpertsDown => {
                    item.tensor.rank * top_k
                }
                _ => item.tensor.rank,
            })
            .max()
            .unwrap_or(0);
        let alloc = |len: usize| {
            stream
                .alloc_zeros::<f32>(len)
                .map_err(|error| alloc_or_backend("allocate low-rank scratch", &error, len * 4))
        };
        Ok(Self {
            down,
            up,
            scratch: if width == 0 {
                None
            } else {
                Some(alloc(width)?)
            },
            rows_scratch: match chunk {
                Some(chunk) if width > 0 => Some(alloc(chunk * width)?),
                _ => None,
            },
            held: Vec::new(),
        })
    }

    /// The two launches of `tensor` at `site`, for `m` tokens.
    fn ops(
        &self,
        stream: &Arc<CudaStream>,
        tensor: &Qwen4LowRankResidentTensor,
        site: Site,
        scratch: &CudaSlice<f32>,
        phase: Qwen4ResidentPhase,
    ) -> Result<[RowsOp; 2], BackendError> {
        let slots = to_u32(site.slots, "low-rank slots")?;
        let rank_blocks = to_u32(tensor.rank.div_ceil(8), "low-rank rank")?;
        let row_blocks = blocks(tensor.rows, ELEMENTWISE_THREADS)?;
        let t = Arg::Ptr(dptr(scratch, stream));
        let m = |value: usize| Arg::I32(i32::try_from(value).unwrap_or(i32::MAX));
        let rank = Arg::I32(to_i32(tensor.rank, "low-rank rank")?);
        let i32_slots = Arg::I32(to_i32(site.slots, "low-rank slots")?);
        let ids_token = Arg::I32(to_i32(site.ids_token, "low-rank id stride")?);
        let down = RowsOp {
            function: self.down,
            grid: Box::new(move |rows| (rank_blocks, slots, per_rows(rows, 1))),
            block: (256, 1, 1),
            shared: Box::new(|_| 0),
            args: vec![
                RowsArg::Fixed(Arg::Ptr(dptr(&tensor.v, stream))),
                RowsArg::Fixed(Arg::Ptr(site.x)),
                RowsArg::Fixed(Arg::I32(to_i32(site.x_token, "low-rank input stride")?)),
                RowsArg::Fixed(Arg::I32(to_i32(site.x_slot, "low-rank input slot")?)),
                RowsArg::Fixed(Arg::Ptr(site.ids)),
                RowsArg::Fixed(ids_token),
                RowsArg::Fixed(t),
                RowsArg::Fixed(rank),
                RowsArg::Fixed(Arg::I32(to_i32(tensor.columns, "low-rank columns")?)),
                RowsArg::Fixed(i32_slots),
                RowsArg::Rows(Box::new(m)),
            ],
            phase,
        };
        let up = RowsOp {
            function: self.up,
            grid: Box::new(move |rows| (row_blocks, slots, per_rows(rows, 1))),
            block: (ELEMENTWISE_THREADS, 1, 1),
            shared: Box::new(|_| 0),
            args: vec![
                RowsArg::Fixed(Arg::Ptr(dptr(&tensor.u, stream))),
                RowsArg::Fixed(t),
                RowsArg::Fixed(Arg::Ptr(site.ids)),
                RowsArg::Fixed(ids_token),
                RowsArg::Fixed(Arg::Ptr(site.y)),
                RowsArg::Fixed(Arg::I32(to_i32(site.y_token, "low-rank output stride")?)),
                RowsArg::Fixed(Arg::I32(to_i32(site.y_slot, "low-rank output slot")?)),
                RowsArg::Fixed(rank),
                RowsArg::Fixed(Arg::I32(to_i32(tensor.rows, "low-rank rows")?)),
                RowsArg::Fixed(i32_slots),
                RowsArg::Rows(Box::new(m)),
            ],
            phase,
        };
        Ok([down, up])
    }

    /// `layer`'s correction of `target`, checked against its geometry.
    fn find<'s>(
        corrections: &mut LayerCorrections<'s>,
        target: Qwen4LowRankTarget,
        geometry: (usize, usize, usize),
    ) -> Result<Option<&'s Arc<Qwen4LowRankResidentTensor>>, BackendError> {
        let Some(tensor) = corrections.take(target) else {
            return Ok(None);
        };
        let (experts, rows, columns) = geometry;
        if (tensor.experts, tensor.rows, tensor.columns) != (experts, rows, columns) {
            return Err(invalid(format!(
                "resident Qwen4 layer {} {target:?} correction is {}x{}x{}, expected \
                 {experts}x{rows}x{columns}",
                corrections.layer, tensor.experts, tensor.rows, tensor.columns
            )));
        }
        Ok(Some(tensor))
    }

    /// The decode launches of `target`'s correction, if the layer has one;
    /// `geometry` is `(experts, rows, columns)`.
    ///
    /// # Errors
    /// A correction of the wrong geometry or a site beyond the kernel ABI.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode(
        &mut self,
        planner: &mut Planner<'_>,
        corrections: &mut LayerCorrections<'_>,
        target: Qwen4LowRankTarget,
        geometry: (usize, usize, usize),
        site: Site,
        phase: Qwen4ResidentPhase,
    ) -> Result<(), BackendError> {
        let Some(tensor) = Self::find(corrections, target, geometry)? else {
            return Ok(());
        };
        let scratch = self
            .scratch
            .as_ref()
            .ok_or_else(|| invalid("low-rank scratch is missing"))?;
        for op in self.ops(planner.stream, tensor, site, scratch, phase)? {
            planner.ops.push(op.instantiate(1));
        }
        self.held.push(Arc::clone(tensor));
        Ok(())
    }

    /// The batched prefill launches of `target`'s correction, if the layer has one.
    ///
    /// # Errors
    /// As [`Self::decode`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rows(
        &mut self,
        stream: &Arc<CudaStream>,
        ops: &mut Vec<RowsOp>,
        corrections: &mut LayerCorrections<'_>,
        target: Qwen4LowRankTarget,
        geometry: (usize, usize, usize),
        site: Site,
        phase: Qwen4ResidentPhase,
    ) -> Result<(), BackendError> {
        let Some(tensor) = Self::find(corrections, target, geometry)? else {
            return Ok(());
        };
        let scratch = self
            .rows_scratch
            .as_ref()
            .ok_or_else(|| invalid("low-rank prefill scratch is missing"))?;
        ops.extend(self.ops(stream, tensor, site, scratch, phase)?);
        self.held.push(Arc::clone(tensor));
        Ok(())
    }
}
