//! The `CudaBackend`: mpgemm dispatch (tiled/IMMA/sparse/SALT), weight upload,
//! autotune glue, device queries and backend registration
//! (P2a split: move-only from `cuda/mod.rs`).

use super::*;
use cudarc::driver::{HostSlice, PinnedHostSlice, SyncOnDrop};
use tritium_format::salt_v2::SaltV2Codec;
use tritium_format::salt_v2_package::{
    SALT_V2_ALLOCATION_TILE_SIZE, SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES,
    SaltV2IndexedRuntimeLedger, SaltV2ScaleUpdate, SaltV2Tensor, SaltV2Transform,
    pack_salt_v2_plane, unpack_salt_v2_plane_into,
};

mod attention;
mod decoder;
mod decoder_plan;
mod delta_mixer;
pub(super) mod deltanet;
mod qtea;
mod qwen4_moe;
pub use qtea::{
    QTEA_DEVICE_SWIGLU_NUMERICAL_ID, QteaCudaAllocationLedger, QteaCudaLimits, QteaResidentTensor,
    QteaSwiGluAllocationLedger,
};
pub(super) mod qwen35_resident;
pub(super) mod qwen4_resident;
pub(super) mod qwen4_rotation;
mod salt_v2_ragged_upload;
mod salt_v2_reader_upload;
mod salt_v2_runtime;
mod semantic;
mod swiglu_workspace;
pub use salt_v2_runtime::SaltV2GatherReceipt;
pub use swiglu_workspace::{
    SwiGluWorkspaceKind, SwiGluWorkspacePlan, SwiGluWorkspaceResources, SwiGluWorkspaceSnapshot,
};

/// A logical prefix of cudarc page-locked memory.
///
/// cudarc 0.19 does not expose pinned host views. Delegating the synchronization
/// guard to the owner keeps the page-locked allocation's event semantics while
/// allowing bounded copies for unequal parameter leaves.
struct PinnedPrefix<'a, T> {
    owner: &'a mut PinnedHostSlice<T>,
    len: usize,
}

#[allow(unsafe_code)]
// SAFETY: both methods delegate to the owning `PinnedHostSlice`, retain its
// `SyncOnDrop`, and only narrow the returned slice to a validated prefix.
impl<T> HostSlice<T> for PinnedPrefix<'_, T> {
    fn len(&self) -> usize {
        self.len
    }

    unsafe fn stream_synced_slice<'a>(
        &'a self,
        stream: &'a CudaStream,
    ) -> (&'a [T], SyncOnDrop<'a>) {
        // SAFETY: the delegated slice is used only with `stream`; `new`
        // validates that `len` is within the owner allocation.
        let (slice, sync) = unsafe { self.owner.stream_synced_slice(stream) };
        (&slice[..self.len], sync)
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a CudaStream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        // SAFETY: the delegated slice is used only with `stream`; `new`
        // validates that `len` is within the owner allocation.
        let (slice, sync) = unsafe { self.owner.stream_synced_mut_slice(stream) };
        (&mut slice[..self.len], sync)
    }
}

impl<'a, T> PinnedPrefix<'a, T> {
    fn new(owner: &'a mut PinnedHostSlice<T>, len: usize) -> Result<Self, BackendError> {
        if len > owner.len() {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: owner.len(),
            });
        }
        Ok(Self { owner, len })
    }
}

/// Compact Track D rows keep only TQ2's 2-bit `qs` payload; scales are f32 sidecars.
const TRAINING_SALT_QK: usize = tritium_format::QK_K;
const TRAINING_SALT_QS_BYTES: usize = TRAINING_SALT_QK / 4;
const TRAINING_SALT_TILE_X: u32 = 32;
const TRAINING_SALT_TILE_M: u32 = 4;
const TRAINING_SALT_EXACT_TILE_M: u32 = 16;
const KERNEL_NAME_SALT_TRAINING_FORWARD_TILED: &str = "salt_training_forward_tiled";
const KERNEL_NAME_SALT_TRAINING_GRAD_A_TILED: &str = "salt_training_grad_a_tiled";
const HESTIA_TAU_ITEMS_PER_THREAD: usize = 8;
const HESTIA_TAU_REDUCTION_CHUNK: usize = THREADS_PER_BLOCK as usize * HESTIA_TAU_ITEMS_PER_THREAD;

fn conv1d_kernel_geometry(
    config: &tritium_train::ops::conv1d::Conv1dCfg,
    l_out: usize,
) -> Result<[i32; 10], BackendError> {
    let values = [
        config.batch,
        config.c_in,
        config.c_out,
        config.l_in,
        config.k,
        config.stride,
        config.dilation,
        config.pad_left,
        config.groups,
        l_out,
    ];
    let mut result = [0_i32; 10];
    for (target, value) in result.iter_mut().zip(values) {
        *target = i32::try_from(value)
            .map_err(|_| BackendError::InvalidInput("Conv1d geometry exceeds i32::MAX".into()))?;
    }
    Ok(result)
}

fn conv2d_kernel_geometry(
    config: &tritium_train::ops::conv2d::Conv2dCfg,
    height_out: usize,
    width_out: usize,
) -> Result<[i32; 16], BackendError> {
    let values = [
        config.batch,
        config.c_in,
        config.c_out,
        config.input_h,
        config.input_w,
        config.kernel_h,
        config.kernel_w,
        config.stride_h,
        config.stride_w,
        config.dilation_h,
        config.dilation_w,
        config.pad_top,
        config.pad_left,
        config.groups,
        height_out,
        width_out,
    ];
    let mut result = [0_i32; 16];
    for (target, value) in result.iter_mut().zip(values) {
        *target = i32::try_from(value)
            .map_err(|_| BackendError::InvalidInput("Conv2d geometry exceeds i32::MAX".into()))?;
    }
    Ok(result)
}

fn attention_kernel_geometry(
    config: &tritium_train::ops::attention::AttentionCfg,
) -> Result<[i32; 5], BackendError> {
    let values = [
        config.seq,
        config.n_head,
        config.n_kv_head,
        config.head_dim,
        usize::from(config.causal),
    ];
    let mut result = [0_i32; 5];
    for (target, value) in result.iter_mut().zip(values) {
        *target = i32::try_from(value).map_err(|_| {
            BackendError::InvalidInput("attention geometry exceeds i32::MAX".into())
        })?;
    }
    Ok(result)
}

#[derive(Clone, Copy)]
enum TrainingSaltDispatch {
    Exact,
    Fast,
    // Referenced by non-test dispatch selection even though only tests request
    // it directly; cfg(test) would remove a variant needed by production code.
    #[allow(dead_code)]
    ScalarExact,
    #[allow(dead_code)]
    ScalarFast,
}

/// A SALT multi-plane projection, resident in VRAM: the plane-major TQ2_0 planes
/// uploaded once, plus the geometry the `salt_mpgemm_tiled_f32` kernel needs.
///
/// Unlike [`ResidentLinear`] (the W1.58A8 path: int8-quantized activation + a
/// per-channel scale), a SALT linear feeds the kernel the **raw f32 activation**
/// and the per-block scales packed in the planes — the contract
/// [`tritium_format::dequant_salt_row`] defines. Built by [`CudaBackend::upload_salt`]
/// and run by [`CudaBackend::salt_forward`]; the kernel itself is gated bit-for-bit
/// against the dequant reference by `salt_mpgemm_matches_dequant_reference`.
#[derive(Debug)]
pub struct SaltResidentLinear {
    /// Plane-major packed weight `[T, N, row_bytes]`: plane `p`, row `ni` at
    /// `p*N*row_bytes + ni*row_bytes`. Uploaded once; reused across decode steps.
    pub(super) device: Arc<CudaSlice<u8>>,
    /// Output channels (`N`).
    pub(super) n: usize,
    /// Contraction dimension (`K`).
    pub(super) k: usize,
    /// TQ2_0 bytes per plane-row (`num_blocks(k) * TQ2_0_BLOCK_BYTES`).
    pub(super) row_bytes: usize,
    /// Realized plane count `T` (max over rows; ragged rows zero-padded on upload).
    pub(super) t_planes: usize,
}

/// Exact requested `CudaSlice` byte ledger for one resident SALT V2 rank-2 tensor.
///
/// This counts logical buffer lengths requested by this handle, not allocator
/// rounding, retained pool capacity, CUDA context/module memory, or unrelated
/// allocations. `dense_weight_bytes()` is structurally zero because upload
/// retains codec payloads and reconstructs coefficients only inside the
/// contraction kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaltV2ResidentAllocationReceipt {
    codec: SaltV2Codec,
    runtime: SaltV2IndexedRuntimeLedger,
}

impl SaltV2ResidentAllocationReceipt {
    fn new(codec: SaltV2Codec, runtime: SaltV2IndexedRuntimeLedger) -> Self {
        Self { codec, runtime }
    }

    /// Codec used by every resident plane.
    #[must_use]
    pub fn codec(self) -> SaltV2Codec {
        self.codec
    }

    /// Encoded D2/B3/S34 bytes resident on the device.
    #[must_use]
    pub fn payload_bytes(self) -> u64 {
        self.runtime.payload_bytes()
    }

    /// Tensor-declared f16 scale bytes resident on the device.
    #[must_use]
    pub fn scale_bytes(self) -> u64 {
        self.runtime.scale_bytes()
    }

    /// Complete two-bit allocation-map bytes resident on the device.
    #[must_use]
    pub fn map_bytes(self) -> u64 {
        self.runtime.allocation_map_bytes()
    }

    /// Coarse plane-rank prefix bytes resident on the device.
    #[must_use]
    pub fn rank_prefix_bytes(self) -> u64 {
        self.runtime.rank_prefix_bytes()
    }

    /// Logical two-bit allocation-map size, including scalar-carried tail bits.
    #[must_use]
    pub fn allocation_map_bits(self) -> u64 {
        self.runtime.allocation_map_bits()
    }

    /// Allocation-map tail bits carried in the resident handle/kernel scalar.
    #[must_use]
    pub fn allocation_map_embedded_bits(self) -> u64 {
        self.runtime.allocation_map_embedded_bits()
    }

    /// Dense dequantized weight bytes, always zero.
    #[must_use]
    pub fn dense_weight_bytes(self) -> u64 {
        self.runtime.dense_shadow_bytes()
    }

    /// Sum of payload, scales, complete map bytes, and coarse rank prefixes.
    #[must_use]
    pub fn steady_resident_bytes(self) -> u64 {
        self.runtime.steady_resident_bytes()
    }

    /// Shared checked indexed-runtime plan verified against the uploaded buffers.
    #[must_use]
    pub fn runtime_ledger(self) -> SaltV2IndexedRuntimeLedger {
        self.runtime
    }
}

/// Device-resident SALT V2 tensor retaining physical codec bytes, a compact
/// allocation map, and bounded-scan rank prefixes without a dense shadow.
#[derive(Debug)]
pub struct SaltV2ResidentTensor {
    stream: Arc<CudaStream>,
    payload: CudaSlice<u8>,
    scales: CudaSlice<u16>,
    index_metadata: Option<CudaSlice<u8>>,
    index_metadata_host: Vec<u8>,
    tensor_index: Option<usize>,
    rows: usize,
    columns: usize,
    tile_count: usize,
    plane_count: usize,
    codec_tag: u32,
    codec: SaltV2Codec,
    scale_group_size: u32,
    allocation_map_bytes: u32,
    rank_prefix_count: u32,
    terminal_map_value: u32,
    receipt: SaltV2ResidentAllocationReceipt,
}

impl SaltV2ResidentTensor {
    /// Exact persistent device-allocation receipt for this tensor.
    #[must_use]
    pub fn allocation_receipt(&self) -> SaltV2ResidentAllocationReceipt {
        self.receipt
    }

    /// Output rows in the row-major semantic matrix.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Contraction columns in the row-major semantic matrix.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Physical record index in the source package, if loaded through its reader.
    #[must_use]
    pub fn tensor_index(&self) -> Option<usize> {
        self.tensor_index
    }

    /// Replace scales for one package tensor without rebuilding its packed arenas.
    ///
    /// Every target is validated against the resident packed trits before mutation.
    /// Only each target plane (at most one allocation tile) is copied back for the
    /// zero-scale safety check. Updates are written to a cloned scale arena and the
    /// arena is swapped only after all writes enqueue successfully. The returned
    /// byte count is the exact temporary device scale-arena allocation required by
    /// this transactional update; callers must include it in peak-memory evidence.
    ///
    /// # Errors
    /// Rejects non-package residents, mismatched or non-canonical targets, malformed
    /// scales, scale ranges outside the resident arena, codec errors, or CUDA errors.
    pub fn apply_scale_updates<'a>(
        &mut self,
        tensor_index: usize,
        updates: &'a [SaltV2ScaleUpdate],
    ) -> Result<u64, BackendError> {
        let fail = |message: &str| BackendError::InvalidInput(message.to_owned());
        if self.tensor_index != Some(tensor_index) {
            return Err(fail(
                "SALT V2 update tensor index does not match package resident",
            ));
        }
        if updates.is_empty() {
            return Err(fail("SALT V2 scale update set is empty"));
        }

        let scale_group_size = usize::try_from(self.scale_group_size)
            .map_err(|_| fail("SALT V2 scale-group size exceeds host usize"))?;
        let mut decoded = Vec::new();
        let mut previous = None;
        let mut staged: Vec<(core::ops::Range<usize>, &'a [half::f16])> = Vec::new();
        staged
            .try_reserve_exact(updates.len())
            .map_err(|_| BackendError::OutOfMemory {
                requested: updates
                    .len()
                    .saturating_mul(
                        core::mem::size_of::<(core::ops::Range<usize>, &[half::f16])>(),
                    ),
            })?;

        for update in updates {
            let target = (
                update.tensor_index(),
                update.tile_index(),
                update.plane_index(),
            );
            if target.0 != tensor_index || previous.is_some_and(|old| target <= old) {
                return Err(fail(
                    "SALT V2 targets must match this tensor and be unique canonical order",
                ));
            }
            previous = Some(target);
            let (logical_len, plane_count, plane_rank) = self.update_tile_metadata(target.1)?;
            if target.2 >= plane_count {
                return Err(fail("SALT V2 update plane index is out of range"));
            }
            let scale_count = logical_len.div_ceil(scale_group_size);
            if update.scales().len() != scale_count
                || update
                    .scales()
                    .iter()
                    .any(|scale| !scale.is_finite() || scale.to_f32() < 0.0)
            {
                return Err(fail("SALT V2 replacement scales are malformed"));
            }

            if update.scales().contains(&half::f16::ZERO) {
                let payload_start =
                    self.update_payload_offset(plane_rank, target.2, logical_len)?;
                let payload_len = Self::packed_plane_bytes(self.codec, logical_len)?;
                let payload_end = payload_start
                    .checked_add(payload_len)
                    .ok_or_else(|| fail("SALT V2 update payload range overflows"))?;
                if payload_end > self.payload.len() {
                    return Err(fail("SALT V2 update payload range is absent"));
                }
                let packed = self
                    .stream
                    .clone_dtoh(&self.payload.slice(payload_start..payload_end))
                    .map_err(|error| driver_err("read SALT V2 update plane", &error))?;
                unpack_salt_v2_plane_into(self.codec, &packed, logical_len, &mut decoded)
                    .map_err(|error| fail(&format!("decode SALT V2 update plane: {error}")))?;
                for (group, scale) in decoded.chunks(scale_group_size).zip(update.scales()) {
                    if *scale == half::f16::ZERO && group.iter().any(|trit| trit.get() != 0) {
                        return Err(fail("zero replacement scale would erase nonzero trits"));
                    }
                }
            }

            let scale_start = plane_rank
                .checked_mul(SALT_V2_ALLOCATION_TILE_SIZE / scale_group_size)
                .and_then(|offset| offset.checked_add(target.2.checked_mul(scale_count)?))
                .ok_or_else(|| fail("SALT V2 update scale offset overflows"))?;
            let scale_end = scale_start
                .checked_add(scale_count)
                .ok_or_else(|| fail("SALT V2 update scale range overflows"))?;
            if scale_end > self.scales.len() {
                return Err(fail("SALT V2 update scale range is absent"));
            }
            staged.push((scale_start..scale_end, update.scales()));
        }

        let scratch_bytes_usize = self
            .scales
            .len()
            .checked_mul(core::mem::size_of::<u16>())
            .ok_or_else(|| fail("SALT V2 scale scratch byte count overflows usize"))?;
        let scratch_bytes = u64::try_from(scratch_bytes_usize)
            .map_err(|_| fail("SALT V2 scale scratch byte count overflows u64"))?;
        let mut replacement = self.stream.clone_dtod(&self.scales).map_err(|error| {
            alloc_or_backend("clone SALT V2 scale arena", &error, scratch_bytes_usize)
        })?;
        for (range, scales) in staged {
            let mut bits = Vec::new();
            bits.try_reserve_exact(scales.len())
                .map_err(|_| BackendError::OutOfMemory {
                    requested: scales.len().saturating_mul(core::mem::size_of::<u16>()),
                })?;
            bits.extend(scales.iter().map(|scale| scale.to_bits()));
            self.stream
                .memcpy_htod(&bits, &mut replacement.slice_mut(range))
                .map_err(|error| driver_err("write candidate SALT V2 scales", &error))?;
        }
        self.scales = replacement;
        Ok(scratch_bytes)
    }

    fn update_tile_metadata(
        &self,
        tile_index: usize,
    ) -> Result<(usize, usize, usize), BackendError> {
        let fail = |message: &str| BackendError::InvalidInput(message.to_owned());
        if tile_index >= self.tile_count {
            return Err(fail("SALT V2 update tile index is out of range"));
        }
        let tile_start = tile_index
            .checked_mul(SALT_V2_ALLOCATION_TILE_SIZE)
            .ok_or_else(|| fail("SALT V2 update tile offset overflows"))?;
        let logical_len = self
            .rows
            .checked_mul(self.columns)
            .and_then(|coefficients| coefficients.checked_sub(tile_start))
            .ok_or_else(|| fail("SALT V2 update tile starts past tensor end"))?
            .min(SALT_V2_ALLOCATION_TILE_SIZE);
        let map_bytes = usize::try_from(self.allocation_map_bytes)
            .map_err(|_| fail("SALT V2 map length exceeds host usize"))?;
        let map_bits = map_bytes
            .checked_mul(u8::BITS as usize)
            .ok_or_else(|| fail("SALT V2 map bit length overflows"))?;
        let bit = tile_index
            .checked_mul(2)
            .ok_or_else(|| fail("SALT V2 map bit index overflows"))?;
        let code = if bit < map_bits {
            let byte = *self
                .index_metadata_host
                .get(bit / 8)
                .ok_or_else(|| fail("SALT V2 host allocation map is truncated"))?;
            (byte >> (bit % 8)) & 0b11
        } else {
            ((self.terminal_map_value >> (bit - map_bits)) & 0b11) as u8
        };
        let plane_count = usize::from(code) + 1;
        let block = tile_index / SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES;
        let block_start = block * SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES;
        let mut plane_rank = if block == 0 {
            0usize
        } else {
            let prefix_offset = map_bytes
                .checked_add(
                    (block - 1)
                        .checked_mul(core::mem::size_of::<u32>())
                        .ok_or_else(|| fail("SALT V2 rank-prefix offset overflows"))?,
                )
                .ok_or_else(|| fail("SALT V2 rank-prefix offset overflows"))?;
            let end = prefix_offset + core::mem::size_of::<u32>();
            let bytes: [u8; 4] = self
                .index_metadata_host
                .get(prefix_offset..end)
                .ok_or_else(|| fail("SALT V2 host rank-prefix is truncated"))?
                .try_into()
                .map_err(|_| fail("SALT V2 host rank-prefix has invalid width"))?;
            usize::try_from(u32::from_le_bytes(bytes))
                .map_err(|_| fail("SALT V2 rank prefix exceeds host usize"))?
        };
        for current in block_start..tile_index {
            let current_bit = current * 2;
            let current_code = if current_bit < map_bits {
                let byte = *self
                    .index_metadata_host
                    .get(current_bit / 8)
                    .ok_or_else(|| fail("SALT V2 host allocation map is truncated"))?;
                (byte >> (current_bit % 8)) & 0b11
            } else {
                ((self.terminal_map_value >> (current_bit - map_bits)) & 0b11) as u8
            };
            plane_rank = plane_rank
                .checked_add(usize::from(current_code) + 1)
                .ok_or_else(|| fail("SALT V2 plane rank overflows"))?;
        }
        Ok((logical_len, plane_count, plane_rank))
    }

    fn update_payload_offset(
        &self,
        plane_rank: usize,
        plane_index: usize,
        logical_len: usize,
    ) -> Result<usize, BackendError> {
        let full_bytes = Self::packed_plane_bytes(self.codec, SALT_V2_ALLOCATION_TILE_SIZE)?;
        let plane_bytes = Self::packed_plane_bytes(self.codec, logical_len)?;
        plane_rank
            .checked_mul(full_bytes)
            .and_then(|offset| offset.checked_add(plane_index.checked_mul(plane_bytes)?))
            .ok_or_else(|| BackendError::InvalidInput("SALT V2 payload offset overflows".into()))
    }

    fn packed_plane_bytes(codec: SaltV2Codec, logical_len: usize) -> Result<usize, BackendError> {
        let stored_len = if codec == SaltV2Codec::S34 {
            logical_len.div_ceil(4).checked_mul(4).ok_or_else(|| {
                BackendError::InvalidInput("SALT V2 stored trit count overflows".into())
            })?
        } else {
            logical_len
        };
        let bytes = codec
            .ledger(stored_len)
            .map_err(|error| BackendError::InvalidInput(format!("SALT V2 codec length: {error}")))?
            .physical_bytes;
        Ok(bytes)
    }
}

/// Execution label written into every SALT V2 CUDA forward receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SaltV2ForwardMode {
    /// Scalar deterministic kernel with CPU-reference reduction order.
    Exact,
    /// Public fast entry point currently dispatching the exact kernel unchanged.
    ///
    /// Retained for shapes the fast kernel cannot serve, where the fast entry
    /// point still answers with the exact image and must say so.
    FastAliasesExact,
    /// Warp-per-row forward reduced by shuffle instead of the exact kernel's
    /// ordered replay. Reassociates the K-sum, so results are close to the CPU
    /// reference rather than equal to it.
    FastWarpReduce,
    /// Row-streaming forward: a warp reads its row's plane-tile words coalesced
    /// and reduces by shuffle. B3 at scale group 128 only. Close to the CPU
    /// reference rather than equal to it.
    FastRowStream,
}

/// Checked requested-`CudaSlice` ledger for one SALT V2 forward.
///
/// These byte totals cover the handle plus this call's activation/output
/// buffers. They are not a physical CUDA pool/context high-water measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaltV2ForwardReceipt {
    mode: SaltV2ForwardMode,
    resident: SaltV2ResidentAllocationReceipt,
    activation_bytes: u64,
    output_bytes: u64,
    dense_weight_bytes: u64,
    peak_resident_bytes: u64,
}

impl SaltV2ForwardReceipt {
    fn new(
        mode: SaltV2ForwardMode,
        resident: SaltV2ResidentAllocationReceipt,
        activation_elements: usize,
        output_elements: usize,
    ) -> Result<Self, BackendError> {
        let bytes = |elements: usize, field: &str| {
            elements
                .checked_mul(core::mem::size_of::<f32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    BackendError::InvalidInput(format!("SALT V2 {field} byte count overflows u64"))
                })
        };
        let activation_bytes = bytes(activation_elements, "activation")?;
        let output_bytes = bytes(output_elements, "output")?;
        let peak_resident_bytes = resident
            .steady_resident_bytes()
            .checked_add(activation_bytes)
            .and_then(|value| value.checked_add(output_bytes))
            .ok_or_else(|| {
                BackendError::InvalidInput("SALT V2 peak resident byte count overflows u64".into())
            })?;
        Ok(Self {
            mode,
            resident,
            activation_bytes,
            output_bytes,
            dense_weight_bytes: 0,
            peak_resident_bytes,
        })
    }

    /// Exact dispatch label; fast aliasing cannot be mistaken for an optimized kernel.
    #[must_use]
    pub fn mode(self) -> SaltV2ForwardMode {
        self.mode
    }

    /// Persistent encoded-weight and metadata bytes.
    #[must_use]
    pub fn steady_resident_bytes(self) -> u64 {
        self.resident.steady_resident_bytes()
    }

    /// Component-level persistent allocation receipt used by this launch.
    #[must_use]
    pub fn resident_allocation(self) -> SaltV2ResidentAllocationReceipt {
        self.resident
    }

    /// Per-call activation upload bytes.
    #[must_use]
    pub fn activation_bytes(self) -> u64 {
        self.activation_bytes
    }

    /// Per-call device output allocation bytes.
    #[must_use]
    pub fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    /// Dense dequantized weight bytes, always zero.
    #[must_use]
    pub fn dense_weight_bytes(self) -> u64 {
        self.dense_weight_bytes
    }

    /// Persistent bytes plus the activation and output allocations live at launch.
    #[must_use]
    pub fn peak_resident_bytes(self) -> u64 {
        self.peak_resident_bytes
    }
}

/// Host-visible output and checked allocation evidence from a SALT V2 forward.
#[derive(Clone, Debug, PartialEq)]
pub struct SaltV2Forward {
    /// Row-major `[M, N]` output copied from the device.
    pub output: Vec<f32>,
    /// Dispatch label and device allocation accounting.
    pub receipt: SaltV2ForwardReceipt,
}

fn pack_salt_v2_cuda_plane(
    codec: SaltV2Codec,
    trits: &[tritium_core::Trit],
) -> Result<Vec<u8>, BackendError> {
    pack_salt_v2_plane(codec, trits)
        .map_err(|error| BackendError::InvalidInput(format!("SALT V2 codec: {error}")))
}

/// Training-specific resident SALT planes produced directly from a latent f32
/// master. Codes use TQ2's canonical 2-bit addressing but omit its per-block
/// f16 scale; Track A's exact f32 AbsMean lives in the separate `scales` buffer.
/// This is intentionally distinct from [`SaltResidentLinear`]'s inference and
/// on-disk-compatible 66-byte blocks.
#[derive(Debug)]
pub(crate) struct TrainingSaltLinear {
    codes: CudaSlice<u8>,
    scales: CudaSlice<f32>,
    n: usize,
    k: usize,
    row_bytes: usize,
    planes: usize,
    group_size: usize,
    groups_per_row: usize,
}

struct TrainingSaltKernelDims {
    batch: i32,
    rows: i32,
    cols: i32,
    planes: i32,
    row_bytes: i32,
    group_size: i32,
    groups_per_row: i32,
}

#[allow(dead_code)] // accounting is load-bearing in the Track D GPU gate before tape wiring
impl TrainingSaltLinear {
    pub(crate) fn rows(&self) -> usize {
        self.n
    }

    pub(crate) fn cols(&self) -> usize {
        self.k
    }

    pub(crate) fn planes(&self) -> usize {
        self.planes
    }

    pub(crate) fn group_size(&self) -> usize {
        self.group_size
    }

    pub(crate) fn groups_per_row(&self) -> usize {
        self.groups_per_row
    }

    /// Plane-major, then row-major group-scale storage.
    pub(crate) fn scales(&self) -> &CudaSlice<f32> {
        &self.scales
    }

    /// Compact 2-bit code payload bytes, excluding external scales.
    pub(crate) fn packed_bytes(&self) -> usize {
        self.codes.len()
    }

    /// External Track A f32 scale bytes.
    pub(crate) fn scale_bytes(&self) -> usize {
        self.scales.len() * core::mem::size_of::<f32>()
    }

    /// Total resident bytes owned by this packed handle.
    pub(crate) fn resident_bytes(&self) -> usize {
        self.packed_bytes() + self.scale_bytes()
    }

    fn kernel_dims(&self, m: usize) -> Result<TrainingSaltKernelDims, BackendError> {
        let convert = |name: &str, value: usize| {
            i32::try_from(value)
                .map_err(|_| BackendError::InvalidInput(format!("SALT {name} exceeds i32::MAX")))
        };
        Ok(TrainingSaltKernelDims {
            batch: convert("batch", m)?,
            rows: convert("rows", self.n)?,
            cols: convert("cols", self.k)?,
            planes: convert("planes", self.planes)?,
            row_bytes: convert("row bytes", self.row_bytes)?,
            group_size: convert("group size", self.group_size)?,
            groups_per_row: convert("groups per row", self.groups_per_row)?,
        })
    }
}

/// Device metadata for deterministic segmented embedding gradients. Equal
/// token ids are grouped while `positions` stays ascending inside each group.
#[derive(Debug)]
pub(crate) struct EmbedSegments {
    metadata: CudaSlice<i32>,
    unique_rows: usize,
    seq: usize,
}

/// A CUDA execution backend bound to a single device ordinal.
///
/// Construct with [`CudaBackend::new`]; it opens the context, loads the PTX module,
/// resolves the kernel, and caches a friendly `device_id` like `"cuda:0"` plus
/// the driver-reported physical GPU UUID. The
/// underlying [`CudaContext`], [`CudaStream`], and [`CudaModule`] are all
/// reference-counted (`Arc`) by `cudarc`.
#[derive(Debug)]
pub struct CudaBackend {
    /// The backend's owned nonblocking working stream for internal memory/launches.
    /// The stream holds its own `Arc<CudaContext>`, so the context stays alive for
    /// as long as the backend does without a separate field.
    pub(super) stream: Arc<CudaStream>,
    /// Loaded add-only PTX module (kept alive so `func`/`func_tiled` stay valid).
    pub(super) _module: Arc<CudaModule>,
    /// Loaded IMMA PTX module (kept alive so `func_imma`/`func_act_quant` stay
    /// valid). A separate `compute_80` image, distinct from `_module`'s `compute_75`.
    pub(super) _imma_module: Arc<CudaModule>,
    /// The resolved `tq2_0_add_mpgemm` kernel (one thread per output).
    pub(super) func: CudaFunction,
    /// The resolved `tq2_0_add_mpgemm_tiled` kernel (warp per output, shared-mem
    /// staged activations) — the decode path.
    pub(super) func_tiled: CudaFunction,
    /// Fused-scaled variant: folds `act_scale` into the epilogue, eliminating the
    /// separate `scale_mul_f32` launch (v0.6.0 opt #15).
    pub(super) func_tiled_scaled: CudaFunction,
    /// The resolved `salt_mpgemm_tiled_f32` kernel (v0.4.0 SALT multi-plane GEMM),
    /// driven by the resident [`CudaBackend::salt_forward`] path.
    pub(super) func_salt: CudaFunction,
    /// Direct SALT V2 codec PTX kept alive for `func_salt_v2_exact`.
    pub(super) _salt_v2_module: Arc<CudaModule>,
    /// Gated DeltaNet recurrent-step PTX kept alive for `func_deltanet_step`.
    pub(super) _deltanet_module: Arc<CudaModule>,
    pub(super) func_deltanet_step: CudaFunction,
    /// Multi-token DeltaNet recurrence (`KERNEL_NAME_DELTANET_ROWS128`).
    pub(super) func_deltanet_rows128: CudaFunction,
    /// Qwen3.5/3.6 resident decode kernels; the executor resolves functions from
    /// it when it is built, so backends that never serve Qwen pay nothing more.
    pub(super) qwen35_decode_module: Arc<CudaModule>,
    /// Qwen4 MoE routing, expert SwiGLU and combine kernels (`qwen4_moe.cu`),
    /// resolved by whoever drives a Qwen4 MoE layer.
    pub(super) qwen4_moe_module: Arc<CudaModule>,
    pub(super) func_semantic_additive_matmul: CudaFunction,
    pub(super) func_semantic_additive_matmul_ordered_warp: CudaFunction,
    pub(super) func_semantic_additive_matmul_b3_rows_32: CudaFunction,
    pub(super) func_semantic_additive_matmul_b3_groups: CudaFunction,
    pub(super) func_semantic_additive_gather: CudaFunction,
    pub(super) func_semantic_additive_validate_finite: CudaFunction,
    pub(super) func_semantic_basis_sign: CudaFunction,
    pub(super) func_semantic_basis_butterfly: CudaFunction,
    pub(super) func_semantic_basis_finish: CudaFunction,
    pub(super) func_semantic_swiglu: CudaFunction,
    pub(super) func_semantic_activation_check_finite: CudaFunction,
    pub(super) func_semantic_attention: CudaFunction,
    pub(super) func_decoder_dense_gather: CudaFunction,
    pub(super) func_decoder_norm: CudaFunction,
    pub(super) func_decoder_bias: CudaFunction,
    pub(super) func_decoder_add: CudaFunction,
    pub(super) func_decoder_relu2: CudaFunction,
    pub(super) func_decoder_rope: CudaFunction,
    pub(super) func_qwen_query_gate: CudaFunction,
    pub(super) func_qwen_attention_gate: CudaFunction,
    pub(super) func_delta_convolution: CudaFunction,
    pub(super) func_delta_mixer: CudaFunction,
    /// Scalar-correct D2/B3/S34 forward. The first fast API aliases this handle.
    pub(super) func_salt_v2_exact: CudaFunction,
    /// Shared-activation D2/B3/S34 forward used for prefill-shaped launches.
    pub(super) func_salt_v2_tiled: CudaFunction,
    /// Warp-per-row SALT V2 forward (`KERNEL_NAME_SALT_V2_WARP`).
    pub(super) func_salt_v2_warp: CudaFunction,
    /// Tolerance-gated warp forward (`KERNEL_NAME_SALT_V2_WARP_FAST`).
    pub(super) func_salt_v2_warp_fast: CudaFunction,
    /// Row-streaming SALT V2 GEMV (`KERNEL_NAME_SALT_V2_STREAM`).
    pub(super) func_salt_v2_stream: CudaFunction,
    /// Fused multi-tensor row-stream GEMV (`KERNEL_NAME_SALT_V2_STREAM_MULTI`).
    pub(super) func_salt_v2_stream_multi: CudaFunction,
    /// Grouped expert row-stream GEMV (`KERNEL_NAME_SALT_V2_STREAM_EXPERTS`).
    pub(super) func_salt_v2_stream_experts: CudaFunction,
    /// Multi-row prefill row-stream GEMV (`KERNEL_NAME_SALT_V2_STREAM_ROWS`).
    pub(super) func_salt_v2_stream_rows: CudaFunction,
    /// Token-grouped expert multi-row GEMV (`KERNEL_NAME_SALT_V2_STREAM_ROWS_EXPERTS`).
    pub(super) func_salt_v2_stream_rows_experts: CudaFunction,
    /// Per-128-group int8 activation quantizer (`KERNEL_NAME_SALT_V2_QUANT_ACT`).
    pub(super) func_salt_v2_quant_act: CudaFunction,
    /// A8 row-stream GEMV (`KERNEL_NAME_SALT_V2_STREAM_I8`).
    pub(super) func_salt_v2_stream_i8: CudaFunction,
    /// Fused A8 row-stream GEMV (`KERNEL_NAME_SALT_V2_STREAM_I8_MULTI`).
    pub(super) func_salt_v2_stream_i8_multi: CudaFunction,
    /// Exact selected-row reconstruction for SALT V2 token embeddings.
    pub(super) func_salt_v2_gather: CudaFunction,
    /// Tensor-core SALT V2 GEMM (`salt_v2_mma.cu`).
    pub(super) salt_v2_mma: SaltMmaKernels,
    /// DFlash drafter kernels (`dflash.cu`).
    pub(super) dflash_module: Arc<CudaModule>,
    /// Device trap used only by destructive release qualification.
    #[cfg(feature = "device-loss-qualification")]
    pub(super) func_qualification_poison: CudaFunction,
    /// Sparse-aware f32-tiled kernel: bitmap skip for zero blocks (P1 opt).
    #[allow(dead_code)]
    // validated sparse mpgemm kernel; auto-dispatch integration is future (1.x) work
    pub(super) func_tiled_f32_sparse: CudaFunction,
    /// Sparse-aware fused-scaled f32-tiled kernel: bitmap skip + act_scale fold.
    #[allow(dead_code)]
    // validated sparse fused-scaled kernel; auto-dispatch integration is future (1.x) work
    pub(super) func_tiled_i8_scaled_sparse: CudaFunction,
    /// The resolved `tq2_0_imma_mpgemm` kernel (IMMA int8 tensor-core prefill).
    pub(super) func_imma: CudaFunction,
    /// The resolved `act_quant_int8_per_token` kernel (on-device W1.58A8 quant).
    pub(super) func_act_quant: CudaFunction,
    /// Loaded decode PTX module (v0.3.1 device-resident forward), kept alive so its
    /// functions stay valid. Compiled `--fmad=false` to bit-match the host f32 ops.
    pub(super) _decode_module: Arc<CudaModule>,
    /// The resolved `rmsnorm_f32` decode kernel (bit-matches `ops::rmsnorm`).
    // Read only by `rmsnorm` (test-exercised today); `forward_device` wires it into
    // the per-token decode next. W1-in-progress.
    #[allow(dead_code)]
    pub(super) func_rmsnorm: CudaFunction,
    /// The resolved `rmsnorm_quant_f32` decode kernel (fused RMSNorm + int8 act-quant).
    /// Exercised by `rmsnorm_quant_bit_matches_host`; the resident decode path launches
    /// it via its own `f_rmsnorm_quant` handle.
    #[allow(dead_code)]
    pub(super) func_rmsnorm_quant: CudaFunction,
    /// The resolved `rope_apply_f32` decode kernel (bit-matches `ops::rope_apply`).
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(super) func_rope: CudaFunction,
    /// The resolved `softmax_f32` decode kernel (matches `ops::softmax_rows`; expf may
    /// differ ~1 ULP).
    #[allow(dead_code)] // wired into `forward_device` (attention) next; W1-in-progress.
    pub(super) func_softmax: CudaFunction,
    /// Resolved `residual_add_f32` / `embedding_gather_f32` / `lm_head_f32` kernels.
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(super) func_residual: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_embed: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_lm_head: CudaFunction,
    /// The resolved `gqa_attention_decode_f32` kernel (M=1 decode attention).
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(super) func_attn: CudaFunction,
    /// `gqa_attention_split_partial_f32` + `gqa_attention_combine_f32` — the
    /// flash-decoding (split-KV) attention pair (low-N occupancy fix). Resolved here
    /// and exercised by the `attn_split_kv_matches_direct_attention` equivalence gate;
    /// the resident decode wiring (`md_attn`/`gb_attn`) lands next and makes them load-bearing.
    #[allow(dead_code)]
    pub(super) func_attn_split_partial: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_attn_combine: CudaFunction,
    /// The resolved `act_quant_tiled_f32` kernel (on-device A8 quant for the tiled GEMM).
    #[allow(dead_code)] // wired into the device GEMM next; W1-in-progress.
    pub(super) func_act_quant_tiled: CudaFunction,
    /// The resolved `scale_mul_f32` kernel (per-token act-scale fold).
    #[allow(dead_code)] // wired into the device GEMM next; W1-in-progress.
    pub(super) func_scale_mul: CudaFunction,
    /// The resolved `relu2_gate_f32` kernel (BitNet squared-ReLU FFN gate).
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(super) func_relu2_gate: CudaFunction,
    /// Loaded v0.50 training backward PTX module (`--fmad=false`), kept alive so its
    /// gradient functions stay valid.
    pub(super) _grad_module: Arc<CudaModule>,
    /// The resolved `ternary_matmul_grad_a/_w/_s` kernels (f32 backward, ADR 0007).
    /// The f32 forward companion to the grad kernels (`Y = s·(A·Wᵀ)`), used by the QAT training
    /// step ([`super::train`]).
    pub(super) func_train_forward: CudaFunction,
    /// Gradient-checked against the `tritium-train` CPU vjp oracle; wired into the QAT training
    /// step ([`super::train`]).
    pub(super) func_grad_a: CudaFunction,
    pub(super) func_grad_w: CudaFunction,
    pub(super) func_grad_s: CudaFunction,
    /// Packed TQ2_0 first-order VJP kernels for framework-native ternary Linear.
    pub(super) func_projected_grad_a: CudaFunction,
    pub(super) func_projected_grad_weight: CudaFunction,
    /// Raw handles for validated framework-owned pointers and caller streams.
    pub(super) external_kernels: OnceLock<ExternalCudaKernels>,
    /// ADR 0027 Track A: per-row SALT residual quantization on resident f32 buffers.
    #[allow(dead_code)] // consumed by DeviceTrainer in the next Track A slice
    pub(super) func_salt_quantize_fwd: CudaFunction,
    /// ADR 0027 Track A: fused AdamW update on resident master/moment buffers.
    #[allow(dead_code)] // consumed by DeviceTrainer in the next Track A slice
    pub(super) func_adamw_step: CudaFunction,
    /// Grouped SALT quantize with optional per-group Hadamard rotation.
    #[allow(dead_code)] // consumed by the grouped-fitter parity gate and DeviceTrainer
    pub(super) func_salt_quantize_grouped: CudaFunction,
    pub(super) func_salt_quantize_grouped_geometric: CudaFunction,
    /// Lever 5: block-wise int8 AdamW update (int8 moments + per-block scales).
    #[allow(dead_code)] // consumed by the int8-Adam gate and DeviceTrainer int8 path
    pub(super) func_adamw_step_8bit: CudaFunction,
    /// Lever 5: AdamW on a bf16 master with stochastic rounding.
    #[allow(dead_code)] // consumed by the bf16-master gate and DeviceTrainer bf16 path
    pub(super) func_adamw_step_bf16_master: CudaFunction,
    /// Lever 5: in-place stochastic round of an f32 buffer onto the bf16 grid.
    #[allow(dead_code)] // consumed by the DeviceTrainer bf16-master validation path
    pub(super) func_sr_round_to_bf16grid: CudaFunction,
    /// ADR 0027 Track D: compact SALT pack, forward, and activation gradient.
    #[allow(dead_code)] // consumed by the Track D backend entry points below
    pub(super) func_salt_pack_training: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_forward: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_grad_a: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_forward_exact: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_grad_a_exact: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_forward_exact_tiled: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_grad_a_exact_tiled: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_forward_tiled: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_grad_a_tiled: CudaFunction,
    #[allow(dead_code)]
    pub(super) func_salt_training_embed: CudaFunction,
    /// plan 0043 P2.2 device-resident glue: elementwise silu/mul/add fwd/bwd + grad accumulate.
    pub(super) func_silu_fwd: CudaFunction,
    pub(super) func_silu_bwd: CudaFunction,
    pub(super) func_ew_mul_fwd: CudaFunction,
    pub(super) func_ew_mul_bwd: CudaFunction,
    pub(super) func_ew_add_fwd: CudaFunction,
    pub(super) func_accumulate: CudaFunction,
    /// plan 0043 P2.3 device-resident training RMSNorm (sequential order; forward, per-row inv, grads).
    pub(super) func_rmsnorm_train_fwd: CudaFunction,
    pub(super) func_rmsnorm_train_inv: CudaFunction,
    pub(super) func_rmsnorm_train_grad_x: CudaFunction,
    pub(super) func_rmsnorm_train_grad_w: CudaFunction,
    /// plan 0043 P2.4 device-resident attention glue.
    pub(super) func_softmax_fwd: CudaFunction,
    pub(super) func_softmax_bwd: CudaFunction,
    pub(super) func_causal_mask_fwd: CudaFunction,
    pub(super) func_causal_mask_bwd: CudaFunction,
    pub(super) func_rope_apply: CudaFunction,
    pub(super) func_slice_cols_fwd: CudaFunction,
    pub(super) func_copy_into_cols: CudaFunction,
    pub(super) func_transpose_fwd: CudaFunction,
    pub(super) func_embed_gather_fwd: CudaFunction,
    pub(super) func_embed_gather_bwd: CudaFunction,
    /// ADR 0027 Track B: deterministic segmented embedding gradient.
    pub(super) func_embed_gather_bwd_segmented: CudaFunction,
    pub(super) func_softmax_xent_bwd: CudaFunction,
    pub(super) func_topk_kd_bwd: CudaFunction,
    pub(super) func_scale_const: CudaFunction,
    pub(super) func_bias_fwd: CudaFunction,
    pub(super) func_bias_bwd: CudaFunction,
    pub(super) func_relu2_fwd: CudaFunction,
    pub(super) func_relu2_bwd: CudaFunction,
    pub(super) func_mse_fwd: CudaFunction,
    pub(super) func_mse_bwd: CudaFunction,
    pub(super) func_softmax_xent_fwd: CudaFunction,
    pub(super) func_topk_kd_fwd: CudaFunction,
    pub(super) func_ste_fwd: CudaFunction,
    pub(super) func_ste_bwd: CudaFunction,
    pub(super) func_lsq_fwd: CudaFunction,
    pub(super) func_lsq_bwd_weight: CudaFunction,
    pub(super) func_lsq_bwd_alpha: CudaFunction,
    pub(super) func_hestia_fwd: CudaFunction,
    pub(super) func_hestia_bwd_weight: CudaFunction,
    pub(super) func_hestia_bwd_tau: CudaFunction,
    pub(super) func_hestia_bwd_tau_partial: CudaFunction,
    pub(super) func_hestia_bwd_tau_finalize: CudaFunction,
    pub(super) func_fsq_fwd: CudaFunction,
    pub(super) func_fsq_bwd: CudaFunction,
    pub(super) func_salt_bounded_fwd: CudaFunction,
    pub(super) func_sgd_step: CudaFunction,
    pub(super) func_cautious_adamw_prepare: CudaFunction,
    pub(super) func_cautious_adamw_apply: CudaFunction,
    pub(super) func_muon_step: CudaFunction,
    pub(super) func_conv1d_fwd: CudaFunction,
    pub(super) func_conv1d_bwd: CudaFunction,
    pub(super) func_conv2d_fwd: CudaFunction,
    pub(super) func_conv2d_bwd: CudaFunction,
    pub(super) func_attention_fwd: CudaFunction,
    pub(super) func_attention_bwd: CudaFunction,
    /// Backend identifier, e.g. `"cuda:0"`.
    pub(super) device_id: String,
    /// Driver-reported immutable device UUID, qualified by visible ordinal.
    pub(super) physical_device_id: String,
    /// Human-readable device name reported by the driver, e.g. `"NVIDIA H100"`.
    pub(super) device_name: String,
    /// The device's SM arch tag (`"sm_89"` on the 4090), part of the autotune
    /// [`CacheKey`] so a tuned tile is never reused across architectures.
    pub(super) sm_arch: String,
    /// The CUDA driver version (`cuDriverGetVersion`, e.g. `13030`), the cache
    /// invalidation axis — a driver bump can change the JIT'd SASS, so a stale tuned
    /// entry keyed under the old version is ignored.
    pub(super) cuda_version: u32,
    /// Process-lifetime cache of resolved IMMA functions, keyed by the exact
    /// [`TileConfig`] they were rendered for. Compiling a kernel via nvrtc is
    /// expensive, so each distinct tile is compiled at most once per process; the
    /// owning [`CudaModule`] is held alongside so the [`CudaFunction`] stays valid.
    /// A `Mutex` makes the backend `Sync` (the spec trait does not require it, but
    /// the runtime may share a backend across threads). Determinism is unaffected:
    /// the same tile always renders the same source → the same SASS → the same
    /// numerics, whether read from this cache or freshly compiled.
    pub(super) imma_jit: Mutex<HashMap<TileConfig, (Arc<CudaModule>, CudaFunction)>>,
    /// Per-(arch,dtype,shape-bucket,version) resolved winning tile, memoised in
    /// memory so a repeated shape does not re-hit the on-disk cache / re-tune. Seeded
    /// from the on-disk cache via [`tune_or_load`] on first use of a bucket.
    pub(super) tuned_tiles: Mutex<HashMap<CacheKey, TileConfig>>,
    /// Reusable f32 staging allocations for the SALT V2 host-orchestrated
    /// projection path. Qwen prompt/decode invokes hundreds of projections;
    /// retaining these buffers removes a cuMemAlloc/cuMemFree pair per call.
    pub(super) salt_v2_workspace: Mutex<SaltV2Workspace>,
    /// Loaded only for explicit packed QTEA execution, never for legacy init.
    qtea_kernels: Mutex<Option<Arc<qtea::QteaKernels>>>,
    pub(super) semantic_swiglu_enabled: bool,
    pub(super) resident_decoder_budget: Option<usize>,
    swiglu_workspace: Mutex<swiglu_workspace::Cache>,
    swiglu_workspace_resources: Option<SwiGluWorkspaceResources>,
}

/// Process-local pool for transient SALT V2 activation/output buffers.
///
/// Buffers are returned only after the stream readback has completed. The pool
/// is bounded so a workload with many one-off shapes cannot retain unbounded
/// device memory. It is protected by the backend mutex because serving may
/// share one backend across request workers.
#[derive(Debug, Default)]
pub(super) struct SaltV2Workspace {
    buffers: Vec<CudaSlice<f32>>,
}

impl SaltV2Workspace {
    const MAX_BUFFERS: usize = 8;

    fn take(
        &mut self,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Result<CudaSlice<f32>, DriverError> {
        if let Some(index) = self.buffers.iter().position(|buffer| buffer.len() >= len) {
            return Ok(self.buffers.swap_remove(index));
        }
        // SAFETY: `len` is checked by the caller against the kernel ABI and the
        // returned allocation is owned by this backend's CUDA stream.
        #[allow(unsafe_code)]
        unsafe {
            stream.alloc(len)
        }
    }

    fn put(&mut self, buffer: CudaSlice<f32>) {
        if self.buffers.len() < Self::MAX_BUFFERS {
            self.buffers.push(buffer);
        }
    }
}

impl CudaBackend {
    /// Explicitly request a whole standard device-f32 decoder before loading.
    /// The budget covers unique weights/vectors/KV/workspace payload, not driver
    /// overhead. Unsupported graphs or insufficient budgets fail closed.
    /// Existing host dispatch is unchanged without this selection.
    pub fn with_resident_decoder(mut self, max_device_payload_bytes: usize) -> Self {
        if self.resident_decoder_budget.is_none() {
            self.device_id.push_str(":decoder-device-f32");
        }
        self.resident_decoder_budget = Some(max_device_payload_bytes);
        self
    }

    /// Plan structural resident device payload without initializing a CUDA context.
    /// This excludes host/allocator/driver costs and does not certify weight values,
    /// ownership, physical fit, source authentication or model quality.
    /// # Errors
    /// Unsupported geometry/semantics, coefficient lengths or checked extent overflow.
    pub fn plan_decoder_metadata(
        metadata: tritium_spec::DecoderAllocationMetadata<'_>,
        limits: tritium_spec::DecoderLimits,
    ) -> Result<tritium_spec::DecoderPayloadPlan, BackendError> {
        decoder_plan::plan(metadata, limits).map(|plan| plan.payload)
    }
    /// Explicitly opt into device-f32 SwiGLU regions before loading a model.
    /// Device expf may differ from host exp. Default arithmetic is unchanged;
    /// this does not qualify model quality/performance. The backend identity
    /// records the selected mode. No runtime/environment toggle is introduced.
    pub fn with_device_swiglu(mut self) -> Self {
        if !self.semantic_swiglu_enabled {
            self.semantic_swiglu_enabled = true;
            self.device_id.push_str(":swiglu-device-f32");
        }
        self
    }
    /// Whether explicit device-f32 SwiGLU numerical mode was selected.
    /// Not a declaration that every graph/activation family executes on device.
    #[must_use]
    pub fn device_swiglu_enabled(&self) -> bool {
        self.semantic_swiglu_enabled
    }
    /// Open CUDA device `ordinal`, load the TQ2_0 add kernel, and return a backend.
    ///
    /// # Errors
    /// [`BackendError::Backend`] if the device cannot be opened, the PTX module
    /// fails to load, or the kernel symbol is missing (no driver, no GPU, malformed
    /// PTX, …).
    pub fn new(ordinal: usize) -> Result<Self, BackendError> {
        result::init().map_err(|e| driver_err("initialize CUDA driver", &e))?;
        let _context = CurrentContextRestore::capture()?;
        let ctx = CudaContext::new(ordinal).map_err(|e| driver_err("open cuda device", &e))?;
        // A fresh wrapper has no owned allocations/work to migrate. Fork joins
        // prior legacy-stream work by event and establishes multistream tracking
        // without new_stream's first-stream context-wide synchronization, which
        // would conflict with another backend's active graph capture (ADR 0052).
        let stream = ctx
            .default_stream()
            .fork()
            .map_err(|e| driver_err("create backend working stream", &e))?;

        let module = ctx
            .load_module(Ptx::from_src(TQ2_0_ADD_PTX))
            .map_err(|e| driver_err("load tq2_0_add ptx", &e))?;
        let func = module
            .load_function(KERNEL_NAME)
            .map_err(|e| driver_err("resolve tq2_0_add kernel", &e))?;
        let func_tiled = module
            .load_function(KERNEL_NAME_TILED)
            .map_err(|e| driver_err("resolve tq2_0_add_tiled kernel", &e))?;
        let func_tiled_scaled = module
            .load_function(KERNEL_NAME_TILED_SCALED)
            .map_err(|e| driver_err("resolve tq2_0_add_tiled_scaled kernel", &e))?;
        let func_salt = module
            .load_function(KERNEL_NAME_SALT)
            .map_err(|e| driver_err("resolve salt_mpgemm kernel", &e))?;
        let func_tiled_f32_sparse = module
            .load_function(KERNEL_NAME_TILED_F32_SPARSE)
            .map_err(|e| driver_err("resolve tq2_0_add_tiled_f32_sparse kernel", &e))?;
        let func_tiled_i8_scaled_sparse = module
            .load_function(KERNEL_NAME_TILED_I8_SCALED_SPARSE)
            .map_err(|e| driver_err("resolve tq2_0_add_tiled_i8_scaled_sparse kernel", &e))?;

        // The IMMA kernels live in their own compute_80 PTX (the add kernel's
        // compute_75 PTX cannot assemble `mma.m16n8k32`). Loading it JITs to the
        // present device, which the GPU lane guarantees is sm_80+ (the 4090 is
        // sm_89). A pre-sm_80 device would fail here, which is the correct error.
        let imma_module = ctx
            .load_module(Ptx::from_src(TQ2_0_IMMA_PTX))
            .map_err(|e| driver_err("load tq2_0_imma ptx", &e))?;
        let func_imma = imma_module
            .load_function(KERNEL_NAME_IMMA)
            .map_err(|e| driver_err("resolve tq2_0_imma kernel", &e))?;
        let func_act_quant = imma_module
            .load_function(KERNEL_NAME_ACT_QUANT)
            .map_err(|e| driver_err("resolve act_quant kernel", &e))?;

        // The v0.3.1 device-resident decode kernels (their own `--fmad=false` PTX).
        let decode_module = ctx
            .load_module(Ptx::from_src(DECODE_PTX))
            .map_err(|e| driver_err("load decode ptx", &e))?;
        let func_rmsnorm = decode_module
            .load_function(KERNEL_NAME_RMSNORM)
            .map_err(|e| driver_err("resolve rmsnorm kernel", &e))?;
        let func_rmsnorm_quant = decode_module
            .load_function(KERNEL_NAME_RMSNORM_QUANT)
            .map_err(|e| driver_err("resolve rmsnorm_quant kernel", &e))?;
        let func_rope = decode_module
            .load_function(KERNEL_NAME_ROPE)
            .map_err(|e| driver_err("resolve rope kernel", &e))?;
        let func_softmax = decode_module
            .load_function(KERNEL_NAME_SOFTMAX)
            .map_err(|e| driver_err("resolve softmax kernel", &e))?;
        let func_residual = decode_module
            .load_function(KERNEL_NAME_RESIDUAL)
            .map_err(|e| driver_err("resolve residual kernel", &e))?;
        let func_embed = decode_module
            .load_function(KERNEL_NAME_EMBED)
            .map_err(|e| driver_err("resolve embed kernel", &e))?;
        let func_lm_head = decode_module
            .load_function(KERNEL_NAME_LM_HEAD)
            .map_err(|e| driver_err("resolve lm_head kernel", &e))?;
        let func_attn = decode_module
            .load_function(KERNEL_NAME_ATTN)
            .map_err(|e| driver_err("resolve attention kernel", &e))?;
        let func_attn_split_partial = decode_module
            .load_function(KERNEL_NAME_ATTN_SPLIT_PARTIAL)
            .map_err(|e| driver_err("resolve attn split-partial kernel", &e))?;
        let func_attn_combine = decode_module
            .load_function(KERNEL_NAME_ATTN_COMBINE)
            .map_err(|e| driver_err("resolve attn combine kernel", &e))?;
        let func_act_quant_tiled = decode_module
            .load_function(KERNEL_NAME_ACT_QUANT_TILED)
            .map_err(|e| driver_err("resolve act_quant_tiled kernel", &e))?;
        let func_scale_mul = decode_module
            .load_function(KERNEL_NAME_SCALE_MUL)
            .map_err(|e| driver_err("resolve scale_mul kernel", &e))?;
        let func_relu2_gate = decode_module
            .load_function(KERNEL_NAME_RELU2_GATE)
            .map_err(|e| driver_err("resolve relu2_gate kernel", &e))?;

        // Portable and external framework calls use the same pinned image.
        let portable_module = ctx
            .load_module(Ptx::from_src(TRAIN_GRAD_PTX))
            .map_err(|e| driver_err("load portable training kernels", &e))?;
        let func_train_forward = portable_module
            .load_function(KERNEL_NAME_TRAIN_FWD)
            .map_err(|e| driver_err("resolve train_forward kernel", &e))?;
        let func_grad_a = portable_module
            .load_function(KERNEL_NAME_GRAD_A)
            .map_err(|e| driver_err("resolve grad_a kernel", &e))?;
        let func_grad_w = portable_module
            .load_function(KERNEL_NAME_GRAD_W)
            .map_err(|e| driver_err("resolve grad_w kernel", &e))?;
        let func_grad_s = portable_module
            .load_function(KERNEL_NAME_GRAD_S)
            .map_err(|e| driver_err("resolve grad_s kernel", &e))?;
        let func_projected_grad_a = portable_module
            .load_function(KERNEL_NAME_PROJECTED_GRAD_A)
            .map_err(|e| driver_err("resolve tq2_projected_grad_a kernel", &e))?;
        let func_projected_grad_weight = portable_module
            .load_function(KERNEL_NAME_PROJECTED_GRAD_WEIGHT)
            .map_err(|e| driver_err("resolve linear_grad_projected_weight kernel", &e))?;
        let func_salt_quantize_fwd = portable_module
            .load_function(KERNEL_NAME_SALT_QUANTIZE_FWD)
            .map_err(|e| driver_err("resolve salt_quantize_forward kernel", &e))?;
        let func_adamw_step = portable_module
            .load_function(KERNEL_NAME_ADAMW_STEP)
            .map_err(|e| driver_err("resolve adamw_step kernel", &e))?;
        let func_salt_quantize_grouped_geometric = portable_module
            .load_function(KERNEL_NAME_SALT_QUANTIZE_GROUPED_GEOMETRIC)
            .map_err(|e| driver_err("load salt_quantize_forward_grouped_geometric", &e))?;
        let func_salt_quantize_grouped = portable_module
            .load_function(KERNEL_NAME_SALT_QUANTIZE_GROUPED)
            .map_err(|e| driver_err("resolve salt_quantize_forward_grouped kernel", &e))?;
        let func_adamw_step_8bit = portable_module
            .load_function(KERNEL_NAME_ADAMW_STEP_8BIT)
            .map_err(|e| driver_err("resolve adamw_step_8bit kernel", &e))?;
        let func_adamw_step_bf16_master = portable_module
            .load_function(KERNEL_NAME_ADAMW_STEP_BF16_MASTER)
            .map_err(|e| driver_err("resolve adamw_step_bf16_master kernel", &e))?;
        let func_sr_round_to_bf16grid = portable_module
            .load_function(KERNEL_NAME_SR_ROUND_TO_BF16GRID)
            .map_err(|e| driver_err("resolve sr_round_to_bf16grid kernel", &e))?;
        let func_salt_pack_training = portable_module
            .load_function(KERNEL_NAME_SALT_PACK_TRAINING)
            .map_err(|e| driver_err("resolve salt_pack_training kernel", &e))?;
        let func_salt_training_forward = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_FORWARD)
            .map_err(|e| driver_err("resolve salt_training_forward kernel", &e))?;
        let func_salt_training_grad_a = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_GRAD_A)
            .map_err(|e| driver_err("resolve salt_training_grad_a kernel", &e))?;
        let func_salt_training_forward_exact = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_FORWARD_EXACT)
            .map_err(|e| driver_err("resolve salt_training_forward_exact kernel", &e))?;
        let func_salt_training_grad_a_exact = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_GRAD_A_EXACT)
            .map_err(|e| driver_err("resolve salt_training_grad_a_exact kernel", &e))?;
        let func_salt_training_forward_exact_tiled = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_FORWARD_EXACT_TILED)
            .map_err(|e| driver_err("resolve salt_training_forward_exact_tiled kernel", &e))?;
        let func_salt_training_grad_a_exact_tiled = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_GRAD_A_EXACT_TILED)
            .map_err(|e| driver_err("resolve salt_training_grad_a_exact_tiled kernel", &e))?;
        let func_salt_training_forward_tiled = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_FORWARD_TILED)
            .map_err(|e| driver_err("resolve salt_training_forward_tiled kernel", &e))?;
        let func_salt_training_grad_a_tiled = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_GRAD_A_TILED)
            .map_err(|e| driver_err("resolve salt_training_grad_a_tiled kernel", &e))?;
        let func_salt_training_embed = portable_module
            .load_function(KERNEL_NAME_SALT_TRAINING_EMBED)
            .map_err(|e| driver_err("resolve salt_training_embed_gather kernel", &e))?;
        // P2.2 device-resident glue ops (same `--fmad=false` train_grad.ptx module).
        let func_silu_fwd = portable_module
            .load_function(KERNEL_NAME_SILU_FWD)
            .map_err(|e| driver_err("resolve silu_forward kernel", &e))?;
        let func_silu_bwd = portable_module
            .load_function(KERNEL_NAME_SILU_BWD)
            .map_err(|e| driver_err("resolve silu_backward kernel", &e))?;
        let func_ew_mul_fwd = portable_module
            .load_function(KERNEL_NAME_EW_MUL_FWD)
            .map_err(|e| driver_err("resolve ew_mul_forward kernel", &e))?;
        let func_ew_mul_bwd = portable_module
            .load_function(KERNEL_NAME_EW_MUL_BWD)
            .map_err(|e| driver_err("resolve ew_mul_backward kernel", &e))?;
        let func_ew_add_fwd = portable_module
            .load_function(KERNEL_NAME_EW_ADD_FWD)
            .map_err(|e| driver_err("resolve ew_add_forward kernel", &e))?;
        let func_accumulate = portable_module
            .load_function(KERNEL_NAME_ACCUMULATE)
            .map_err(|e| driver_err("resolve accumulate kernel", &e))?;
        let func_rmsnorm_train_fwd = portable_module
            .load_function(KERNEL_NAME_RMSNORM_TRAIN_FWD)
            .map_err(|e| driver_err("resolve rmsnorm_train_forward kernel", &e))?;
        let func_rmsnorm_train_inv = portable_module
            .load_function(KERNEL_NAME_RMSNORM_TRAIN_INV)
            .map_err(|e| driver_err("resolve rmsnorm_train_inv kernel", &e))?;
        let func_rmsnorm_train_grad_x = portable_module
            .load_function(KERNEL_NAME_RMSNORM_TRAIN_GRAD_X)
            .map_err(|e| driver_err("resolve rmsnorm_train_grad_x kernel", &e))?;
        let func_rmsnorm_train_grad_w = portable_module
            .load_function(KERNEL_NAME_RMSNORM_TRAIN_GRAD_W)
            .map_err(|e| driver_err("resolve rmsnorm_train_grad_w kernel", &e))?;
        let func_softmax_fwd = portable_module
            .load_function(KERNEL_NAME_SOFTMAX_FWD)
            .map_err(|e| driver_err("resolve softmax_forward kernel", &e))?;
        let func_softmax_bwd = portable_module
            .load_function(KERNEL_NAME_SOFTMAX_BWD)
            .map_err(|e| driver_err("resolve softmax_backward kernel", &e))?;
        let func_causal_mask_fwd = portable_module
            .load_function(KERNEL_NAME_CAUSAL_MASK_FWD)
            .map_err(|e| driver_err("resolve causal_mask_forward kernel", &e))?;
        let func_causal_mask_bwd = portable_module
            .load_function(KERNEL_NAME_CAUSAL_MASK_BWD)
            .map_err(|e| driver_err("resolve causal_mask_backward kernel", &e))?;
        let func_rope_apply = portable_module
            .load_function(KERNEL_NAME_ROPE_APPLY)
            .map_err(|e| driver_err("resolve rope_apply kernel", &e))?;
        let func_slice_cols_fwd = portable_module
            .load_function(KERNEL_NAME_SLICE_COLS_FWD)
            .map_err(|e| driver_err("resolve slice_cols_forward kernel", &e))?;
        let func_copy_into_cols = portable_module
            .load_function(KERNEL_NAME_COPY_INTO_COLS)
            .map_err(|e| driver_err("resolve copy_into_cols kernel", &e))?;
        let func_transpose_fwd = portable_module
            .load_function(KERNEL_NAME_TRANSPOSE_FWD)
            .map_err(|e| driver_err("resolve transpose_forward kernel", &e))?;
        let func_embed_gather_fwd = portable_module
            .load_function(KERNEL_NAME_EMBED_GATHER_FWD)
            .map_err(|e| driver_err("resolve embed_gather_forward kernel", &e))?;
        let func_embed_gather_bwd = portable_module
            .load_function(KERNEL_NAME_EMBED_GATHER_BWD)
            .map_err(|e| driver_err("resolve embed_gather_backward kernel", &e))?;
        let func_embed_gather_bwd_segmented = portable_module
            .load_function(KERNEL_NAME_EMBED_GATHER_BWD_SEGMENTED)
            .map_err(|e| driver_err("resolve embed_gather_backward_segmented kernel", &e))?;
        let func_softmax_xent_bwd = portable_module
            .load_function(KERNEL_NAME_SOFTMAX_XENT_BWD)
            .map_err(|e| driver_err("resolve softmax_xent_backward kernel", &e))?;
        let func_topk_kd_bwd = portable_module
            .load_function(KERNEL_NAME_TOPK_KD_BWD)
            .map_err(|e| driver_err("resolve topk_kd_backward kernel", &e))?;
        let func_scale_const = portable_module
            .load_function(KERNEL_NAME_SCALE_CONST)
            .map_err(|e| driver_err("resolve scale_const kernel", &e))?;
        let func_bias_fwd = portable_module
            .load_function(KERNEL_NAME_BIAS_FWD)
            .map_err(|e| driver_err("resolve bias_forward kernel", &e))?;
        let func_bias_bwd = portable_module
            .load_function(KERNEL_NAME_BIAS_BWD)
            .map_err(|e| driver_err("resolve bias_backward kernel", &e))?;
        let func_relu2_fwd = portable_module
            .load_function(KERNEL_NAME_RELU2_FWD)
            .map_err(|e| driver_err("resolve relu2_forward kernel", &e))?;
        let func_relu2_bwd = portable_module
            .load_function(KERNEL_NAME_RELU2_BWD)
            .map_err(|e| driver_err("resolve relu2_backward kernel", &e))?;
        let func_mse_fwd = portable_module
            .load_function(KERNEL_NAME_MSE_FWD)
            .map_err(|e| driver_err("resolve mse_forward kernel", &e))?;
        let func_mse_bwd = portable_module
            .load_function(KERNEL_NAME_MSE_BWD)
            .map_err(|e| driver_err("resolve mse_backward kernel", &e))?;
        let func_softmax_xent_fwd = portable_module
            .load_function(KERNEL_NAME_SOFTMAX_XENT_FWD)
            .map_err(|e| driver_err("resolve softmax_xent_forward kernel", &e))?;
        let func_topk_kd_fwd = portable_module
            .load_function(KERNEL_NAME_TOPK_KD_FWD)
            .map_err(|e| driver_err("resolve topk_kd_forward kernel", &e))?;
        let func_ste_fwd = portable_module
            .load_function(KERNEL_NAME_STE_FWD)
            .map_err(|e| driver_err("resolve ste_surrogate_forward kernel", &e))?;
        let func_ste_bwd = portable_module
            .load_function(KERNEL_NAME_STE_BWD)
            .map_err(|e| driver_err("resolve ste_surrogate_backward kernel", &e))?;
        let func_lsq_fwd = portable_module
            .load_function(KERNEL_NAME_LSQ_FWD)
            .map_err(|e| driver_err("resolve lsq_forward kernel", &e))?;
        let func_lsq_bwd_weight = portable_module
            .load_function(KERNEL_NAME_LSQ_BWD_WEIGHT)
            .map_err(|e| driver_err("resolve lsq_backward_weight kernel", &e))?;
        let func_lsq_bwd_alpha = portable_module
            .load_function(KERNEL_NAME_LSQ_BWD_ALPHA)
            .map_err(|e| driver_err("resolve lsq_backward_alpha kernel", &e))?;
        let func_hestia_fwd = portable_module
            .load_function(KERNEL_NAME_HESTIA_FWD)
            .map_err(|e| driver_err("resolve hestia_relax_forward kernel", &e))?;
        let func_hestia_bwd_weight = portable_module
            .load_function(KERNEL_NAME_HESTIA_BWD_WEIGHT)
            .map_err(|e| driver_err("resolve hestia_relax_backward_w kernel", &e))?;
        let func_hestia_bwd_tau = portable_module
            .load_function(KERNEL_NAME_HESTIA_BWD_TAU)
            .map_err(|e| driver_err("resolve hestia_relax_backward_tau kernel", &e))?;
        let func_hestia_bwd_tau_partial = portable_module
            .load_function(KERNEL_NAME_HESTIA_BWD_TAU_PARTIAL)
            .map_err(|e| driver_err("resolve hestia_relax_backward_tau_partial kernel", &e))?;
        let func_hestia_bwd_tau_finalize = portable_module
            .load_function(KERNEL_NAME_HESTIA_BWD_TAU_FINALIZE)
            .map_err(|e| driver_err("resolve hestia_relax_backward_tau_finalize kernel", &e))?;
        let func_fsq_fwd = portable_module
            .load_function(KERNEL_NAME_FSQ_FWD)
            .map_err(|e| driver_err("resolve fsq_forward kernel", &e))?;
        let func_fsq_bwd = portable_module
            .load_function(KERNEL_NAME_FSQ_BWD)
            .map_err(|e| driver_err("resolve fsq_backward kernel", &e))?;
        let func_salt_bounded_fwd = portable_module
            .load_function(KERNEL_NAME_SALT_BOUNDED_FWD)
            .map_err(|e| driver_err("resolve salt_quantize_forward_bounded kernel", &e))?;
        let func_sgd_step = portable_module
            .load_function(KERNEL_NAME_SGD_STEP)
            .map_err(|e| driver_err("resolve sgd_step kernel", &e))?;
        let func_cautious_adamw_prepare = portable_module
            .load_function(KERNEL_NAME_CAUTIOUS_ADAMW_PREPARE)
            .map_err(|e| driver_err("resolve cautious_adamw_prepare kernel", &e))?;
        let func_cautious_adamw_apply = portable_module
            .load_function(KERNEL_NAME_CAUTIOUS_ADAMW_APPLY)
            .map_err(|e| driver_err("resolve cautious_adamw_apply kernel", &e))?;
        let func_muon_step = portable_module
            .load_function(KERNEL_NAME_MUON_STEP)
            .map_err(|e| driver_err("resolve muon_step kernel", &e))?;
        let func_conv1d_fwd = portable_module
            .load_function(KERNEL_NAME_CONV1D_FWD)
            .map_err(|e| driver_err("resolve conv1d_forward_portable kernel", &e))?;
        let func_conv1d_bwd = portable_module
            .load_function(KERNEL_NAME_CONV1D_BWD)
            .map_err(|e| driver_err("resolve conv1d_backward_portable kernel", &e))?;
        let func_conv2d_fwd = portable_module
            .load_function(KERNEL_NAME_CONV2D_FWD)
            .map_err(|e| driver_err("resolve conv2d_forward_portable kernel", &e))?;
        let func_conv2d_bwd = portable_module
            .load_function(KERNEL_NAME_CONV2D_BWD)
            .map_err(|e| driver_err("resolve conv2d_backward_portable kernel", &e))?;
        let func_attention_fwd = portable_module
            .load_function(KERNEL_NAME_ATTENTION_FWD)
            .map_err(|e| driver_err("resolve attention_forward_portable kernel", &e))?;
        let func_attention_bwd = portable_module
            .load_function(KERNEL_NAME_ATTENTION_BWD)
            .map_err(|e| driver_err("resolve attention_backward_portable kernel", &e))?;

        let salt_v2_module = ctx
            .load_module(Ptx::from_src(SALT_V2_PTX))
            .map_err(|e| driver_err("load salt_v2 ptx", &e))?;
        let func_salt_v2_exact = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_EXACT)
            .map_err(|e| driver_err("resolve salt_v2_forward_exact kernel", &e))?;
        let func_salt_v2_tiled = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_TILED)
            .map_err(|e| driver_err("resolve salt_v2_forward_tiled kernel", &e))?;
        let func_salt_v2_warp = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_WARP)
            .map_err(|error| driver_err("load SALT V2 warp forward kernel", &error))?;
        let func_salt_v2_warp_fast = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_WARP_FAST)
            .map_err(|error| driver_err("load SALT V2 fast warp forward kernel", &error))?;
        let func_salt_v2_stream = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_STREAM)
            .map_err(|error| driver_err("load SALT V2 row-stream kernel", &error))?;
        let func_salt_v2_stream_multi = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_STREAM_MULTI)
            .map_err(|error| driver_err("load SALT V2 fused row-stream kernel", &error))?;
        let func_salt_v2_stream_experts = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_STREAM_EXPERTS)
            .map_err(|error| driver_err("load SALT V2 grouped expert row-stream kernel", &error))?;
        let func_salt_v2_stream_rows = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_STREAM_ROWS)
            .map_err(|error| driver_err("load SALT V2 multi-row row-stream kernel", &error))?;
        let func_salt_v2_stream_rows_experts = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_STREAM_ROWS_EXPERTS)
            .map_err(|error| driver_err("load SALT V2 grouped expert multi-row kernel", &error))?;
        let func_salt_v2_quant_act = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_QUANT_ACT)
            .map_err(|error| driver_err("load SALT V2 activation quantizer", &error))?;
        let func_salt_v2_stream_i8 = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_STREAM_I8)
            .map_err(|error| driver_err("load SALT V2 A8 row-stream kernel", &error))?;
        let func_salt_v2_stream_i8_multi = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_STREAM_I8_MULTI)
            .map_err(|error| driver_err("load SALT V2 fused A8 row-stream kernel", &error))?;
        let func_salt_v2_gather = salt_v2_module
            .load_function(KERNEL_NAME_SALT_V2_GATHER)
            .map_err(|e| driver_err("resolve salt_v2_gather_rows kernel", &e))?;
        #[cfg(feature = "device-loss-qualification")]
        #[cfg(oxide_qualification)]
        let fault_module = ctx
            .load_module(Ptx::from_src(include_str!(concat!(
                env!("OUT_DIR"),
                "/qualification.ptx"
            ))))
            .map_err(|e| driver_err("load qualification PTX", &e))?;
        #[cfg(all(feature = "device-loss-qualification", not(oxide_qualification)))]
        let fault_module = &salt_v2_module;
        #[cfg(feature = "device-loss-qualification")]
        let func_qualification_poison = fault_module
            .load_function(KERNEL_NAME_QUALIFICATION_POISON)
            .map_err(|e| driver_err("resolve qualification context-poison kernel", &e))?;

        // Same compute_80 floor as the IMMA module above.
        let salt_v2_mma = SaltMmaKernels::load(&ctx)?;
        let dflash_module = ctx
            .load_module(Ptx::from_src(DFLASH_PTX))
            .map_err(|e| driver_err("load dflash ptx", &e))?;

        let deltanet_module = ctx
            .load_module(Ptx::from_src(QWEN35_DELTANET_PTX))
            .map_err(|e| driver_err("load qwen35_deltanet ptx", &e))?;
        let func_deltanet_rows128 = deltanet_module
            .load_function(KERNEL_NAME_DELTANET_ROWS128)
            .map_err(|e| driver_err("resolve qwen35_deltanet_recurrent_rows128 kernel", &e))?;
        let func_deltanet_step = deltanet_module
            .load_function(KERNEL_NAME_DELTANET_STEP)
            .map_err(|e| driver_err("resolve qwen35_deltanet_recurrent_step kernel", &e))?;
        let semantic_module = ctx
            .load_module(Ptx::from_src(include_str!(concat!(
                env!("OUT_DIR"),
                "/semantic_additive.ptx"
            ))))
            .map_err(|e| driver_err("load semantic additive ptx", &e))?;
        let func_semantic_additive_matmul = semantic_module
            .load_function("semantic_additive_matmul")
            .map_err(|e| driver_err("resolve semantic additive matmul", &e))?;
        let func_semantic_additive_matmul_ordered_warp = semantic_module
            .load_function("semantic_additive_matmul_ordered_warp")
            .map_err(|e| driver_err("resolve ordered packed matmul", &e))?;
        let func_semantic_additive_matmul_b3_rows_32 = semantic_module
            .load_function("semantic_additive_matmul_b3_rows_32")
            .map_err(|e| driver_err("resolve cross-row packed matmul", &e))?;
        let func_semantic_additive_matmul_b3_groups = semantic_module
            .load_function("semantic_additive_matmul_b3_groups")
            .map_err(|e| driver_err("resolve ordered-group packed matmul", &e))?;
        let func_semantic_additive_gather = semantic_module
            .load_function("semantic_additive_gather")
            .map_err(|e| driver_err("resolve semantic additive gather", &e))?;
        let func_semantic_additive_validate_finite = semantic_module
            .load_function("semantic_additive_validate_finite")
            .map_err(|e| driver_err("resolve semantic additive finite validation", &e))?;
        let func_semantic_basis_sign = semantic_module
            .load_function("semantic_basis_sign")
            .map_err(|e| driver_err("resolve semantic basis signs", &e))?;
        let func_semantic_basis_butterfly = semantic_module
            .load_function("semantic_basis_butterfly")
            .map_err(|e| driver_err("resolve semantic basis butterfly", &e))?;
        let func_semantic_basis_finish = semantic_module
            .load_function("semantic_basis_finish")
            .map_err(|e| driver_err("resolve semantic basis normalization", &e))?;
        let func_semantic_swiglu = semantic_module
            .load_function("semantic_swiglu")
            .map_err(|e| driver_err("resolve semantic SwiGLU", &e))?;
        let func_semantic_activation_check_finite = semantic_module
            .load_function("semantic_activation_check_finite")
            .map_err(|e| driver_err("resolve semantic activation finite check", &e))?;
        let func_semantic_attention = semantic_module
            .load_function("semantic_causal_attention")
            .map_err(|e| driver_err("resolve semantic causal attention", &e))?;
        let decoder_function = |name| {
            semantic_module
                .load_function(name)
                .map_err(|e| driver_err("resolve resident decoder function", &e))
        };
        let func_decoder_dense_gather = decoder_function("semantic_decoder_dense_gather")?;
        let func_decoder_norm = decoder_function("semantic_decoder_norm")?;
        let func_decoder_bias = decoder_function("semantic_decoder_bias")?;
        let func_decoder_add = decoder_function("semantic_decoder_add")?;
        let func_decoder_relu2 = decoder_function("semantic_decoder_relu2")?;
        let func_decoder_rope = decoder_function("semantic_decoder_rope")?;
        let func_qwen_query_gate = decoder_function("semantic_qwen_query_gate")?;
        let func_qwen_attention_gate = decoder_function("semantic_qwen_attention_gate")?;
        let func_delta_convolution = decoder_function("semantic_delta_convolution")?;
        let func_delta_mixer = decoder_function("semantic_delta_mixer")?;

        let qwen35_decode_module = ctx
            .load_module(Ptx::from_src(QWEN35_DECODE_PTX))
            .map_err(|e| driver_err("load qwen35_decode ptx", &e))?;
        let qwen4_moe_module = ctx
            .load_module(Ptx::from_src(QWEN4_MOE_PTX))
            .map_err(|e| driver_err("load qwen4_moe ptx", &e))?;

        let device_name = ctx
            .name()
            .unwrap_or_else(|_| "unknown CUDA device".to_owned());
        let device_uuid = ctx
            .uuid()
            .map_err(|e| driver_err("query CUDA device UUID", &e))?;
        let physical_device_id =
            format_cuda_physical_id(ordinal, device_uuid.bytes.map(|byte| byte as u8));

        // SM arch tag for the autotune cache key (e.g. "sm_89" on the 4090). Read the
        // device's compute capability via the driver attributes; default to the IMMA
        // floor `sm_80` if the query fails (the kernel requires sm_80+ anyway).
        let sm_arch = query_sm_arch(&ctx);
        // CUDA driver version for cache invalidation (e.g. 13030 for 13.3).
        let cuda_version = query_driver_version();
        warn_if_cuda_driver_outside_bound_major(cuda_version);

        Ok(Self {
            stream,
            _module: module,
            _imma_module: imma_module,
            func,
            func_tiled,
            func_tiled_scaled,
            func_salt,
            _salt_v2_module: salt_v2_module,
            _deltanet_module: deltanet_module,
            func_deltanet_step,
            func_deltanet_rows128,
            qwen35_decode_module,
            qwen4_moe_module,
            func_semantic_additive_matmul,
            func_semantic_additive_matmul_ordered_warp,
            func_semantic_additive_matmul_b3_rows_32,
            func_semantic_additive_matmul_b3_groups,
            func_semantic_additive_gather,
            func_semantic_additive_validate_finite,
            func_semantic_basis_sign,
            func_semantic_basis_butterfly,
            func_semantic_basis_finish,
            func_semantic_swiglu,
            func_semantic_activation_check_finite,
            func_semantic_attention,
            func_decoder_dense_gather,
            func_decoder_norm,
            func_decoder_bias,
            func_decoder_add,
            func_decoder_relu2,
            func_decoder_rope,
            func_qwen_query_gate,
            func_qwen_attention_gate,
            func_delta_convolution,
            func_delta_mixer,
            func_salt_v2_exact,
            func_salt_v2_tiled,
            func_salt_v2_warp,
            func_salt_v2_warp_fast,
            func_salt_v2_stream,
            func_salt_v2_stream_multi,
            func_salt_v2_stream_experts,
            func_salt_v2_stream_rows,
            func_salt_v2_stream_rows_experts,
            func_salt_v2_quant_act,
            func_salt_v2_stream_i8,
            func_salt_v2_stream_i8_multi,
            func_salt_v2_gather,
            salt_v2_mma,
            dflash_module,
            #[cfg(feature = "device-loss-qualification")]
            func_qualification_poison,
            func_tiled_f32_sparse,
            func_tiled_i8_scaled_sparse,
            func_imma,
            func_act_quant,
            _decode_module: decode_module,
            func_rmsnorm,
            func_rmsnorm_quant,
            func_rope,
            func_softmax,
            func_residual,
            func_embed,
            func_lm_head,
            func_attn,
            func_attn_split_partial,
            func_attn_combine,
            func_act_quant_tiled,
            func_scale_mul,
            func_relu2_gate,
            _grad_module: portable_module,
            func_train_forward,
            func_grad_a,
            func_grad_w,
            func_grad_s,
            func_projected_grad_a,
            func_projected_grad_weight,
            external_kernels: OnceLock::new(),
            func_salt_quantize_fwd,
            func_adamw_step,
            func_salt_quantize_grouped,
            func_salt_quantize_grouped_geometric,
            func_adamw_step_8bit,
            func_adamw_step_bf16_master,
            func_sr_round_to_bf16grid,
            func_salt_pack_training,
            func_salt_training_forward,
            func_salt_training_grad_a,
            func_salt_training_forward_exact,
            func_salt_training_grad_a_exact,
            func_salt_training_forward_exact_tiled,
            func_salt_training_grad_a_exact_tiled,
            func_salt_training_forward_tiled,
            func_salt_training_grad_a_tiled,
            func_salt_training_embed,
            func_silu_fwd,
            func_silu_bwd,
            func_ew_mul_fwd,
            func_ew_mul_bwd,
            func_ew_add_fwd,
            func_accumulate,
            func_rmsnorm_train_fwd,
            func_rmsnorm_train_inv,
            func_rmsnorm_train_grad_x,
            func_rmsnorm_train_grad_w,
            func_softmax_fwd,
            func_softmax_bwd,
            func_causal_mask_fwd,
            func_causal_mask_bwd,
            func_rope_apply,
            func_slice_cols_fwd,
            func_copy_into_cols,
            func_transpose_fwd,
            func_embed_gather_fwd,
            func_embed_gather_bwd,
            func_embed_gather_bwd_segmented,
            func_softmax_xent_bwd,
            func_topk_kd_bwd,
            func_scale_const,
            func_bias_fwd,
            func_bias_bwd,
            func_relu2_fwd,
            func_relu2_bwd,
            func_mse_fwd,
            func_mse_bwd,
            func_softmax_xent_fwd,
            func_topk_kd_fwd,
            func_ste_fwd,
            func_ste_bwd,
            func_lsq_fwd,
            func_lsq_bwd_weight,
            func_lsq_bwd_alpha,
            func_hestia_fwd,
            func_hestia_bwd_weight,
            func_hestia_bwd_tau,
            func_hestia_bwd_tau_partial,
            func_hestia_bwd_tau_finalize,
            func_fsq_fwd,
            func_fsq_bwd,
            func_salt_bounded_fwd,
            func_sgd_step,
            func_cautious_adamw_prepare,
            func_cautious_adamw_apply,
            func_muon_step,
            func_conv1d_fwd,
            func_conv1d_bwd,
            func_conv2d_fwd,
            func_conv2d_bwd,
            func_attention_fwd,
            func_attention_bwd,
            device_id: format!("cuda:{ordinal}"),
            physical_device_id,
            device_name,
            sm_arch,
            cuda_version,
            imma_jit: Mutex::new(HashMap::new()),
            tuned_tiles: Mutex::new(HashMap::new()),
            salt_v2_workspace: Mutex::new(SaltV2Workspace::default()),
            qtea_kernels: Mutex::new(None),
            semantic_swiglu_enabled: false,
            resident_decoder_budget: None,
            swiglu_workspace: Mutex::new(swiglu_workspace::Cache::default()),
            swiglu_workspace_resources: None,
        })
    }

    /// Packed bytes per weight row for `k` trits in TQ2_0.
    pub(super) fn row_bytes(k: usize) -> usize {
        num_blocks(k) * TQ2_0_BLOCK_BYTES
    }

    /// Reject training-backward shapes whose flat-index products would overflow the
    /// device's `int` index arithmetic (the kernels form `m*n`, `n*k`, `m*k` as int32),
    /// which also bounds the `u32` launch grid. A silent `as` truncation would otherwise
    /// give a wrong answer; BitNet shapes are orders of magnitude below this limit.
    pub(super) fn check_grad_launch_bounds(
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        let lim = i32::MAX as usize;
        if m.checked_mul(n).is_none_or(|v| v > lim)
            || n.checked_mul(k).is_none_or(|v| v > lim)
            || m.checked_mul(k).is_none_or(|v| v > lim)
        {
            return Err(BackendError::InvalidInput(format!(
                "grad shape {m}x{n}x{k}: a flat-index product exceeds i32::MAX (device index overflow)"
            )));
        }
        Ok(())
    }

    // ── v0.50 training: f32 ternary-matmul forward + backward (ADR 0007 Gate C) ──
    // The backward kernels mirror `tritium_train::ops::matmul::vjp` and the forward mirrors
    // `::forward`, gradient-checked against them on the GPU lane. htod → launch (one thread per
    // output, sequential reduction, no atomics) → dtoh. Wired into the QAT training step
    // (`super::train`, plan 0013); a future resident engine keeps these buffers on-device.

    /// Device `Y[m,n] = s[n]·Σ_k A[m,k]·W[n,k]`. `a`:[M,K], `w`:[N,K] (STE-quantized weight as f32),
    /// `s`:[N], `y`:[M,N]. Reproduces [`tritium_train::ops::matmul::forward`] (same reduction order +
    /// `--fmad=false`).
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    pub(crate) fn train_forward(
        &self,
        a: &[f32],
        w: &[f32],
        s: &[f32],
        shape: GemmShape,
        y: &mut [f32],
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        if a.len() != m * k || w.len() != n * k || s.len() != n || y.len() != m * n {
            return Err(BackendError::ShapeMismatch {
                expected: m * n,
                got: y.len(),
            });
        }
        Self::check_grad_launch_bounds(m, n, k)?;
        if m * n == 0 {
            return Ok(());
        }
        if k == 0 {
            // Empty contraction: Y[m,n] = s[n]·0 = 0. Avoid a zero-length htod and launch.
            y.fill(0.0);
            return Ok(());
        }
        let d_a = self
            .stream
            .clone_htod(a)
            .map_err(|e| driver_err("train_forward htod a", &e))?;
        let d_w = self
            .stream
            .clone_htod(w)
            .map_err(|e| driver_err("train_forward htod w", &e))?;
        let d_s = self
            .stream
            .clone_htod(s)
            .map_err(|e| driver_err("train_forward htod s", &e))?;
        let mut d_y = self
            .stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|e| driver_err("train_forward alloc", &e))?;
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let threads = THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (((m * n) as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_train_forward);
        launch
            .arg(&d_a)
            .arg(&d_w)
            .arg(&d_s)
            .arg(&mut d_y)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: signature `(const float* a[M,K], const float* w[N,K], const float* s[N],
        // float* y[M,N], int m, int n, int k)`; args pushed in that order; one thread per Y
        // element, guarded by `idx < m*n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch train_forward", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_y, y)
            .map_err(|e| driver_err("train_forward dtoh", &e))?;
        Ok(())
    }

    /// Device `gA[m,k] = Σ_n gy[m,n]·s[n]·W[n,k]`. `gy`:[M,N], `w`:[N,K], `s`:[N], `ga`:[M,K].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    pub(crate) fn grad_a(
        &self,
        gy: &[f32],
        w: &[f32],
        s: &[f32],
        shape: GemmShape,
        ga: &mut [f32],
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        if gy.len() != m * n || w.len() != n * k || s.len() != n || ga.len() != m * k {
            return Err(BackendError::ShapeMismatch {
                expected: m * k,
                got: ga.len(),
            });
        }
        Self::check_grad_launch_bounds(m, n, k)?;
        if m * k == 0 {
            return Ok(());
        }
        let d_gy = self
            .stream
            .clone_htod(gy)
            .map_err(|e| driver_err("grad_a htod gy", &e))?;
        let d_w = self
            .stream
            .clone_htod(w)
            .map_err(|e| driver_err("grad_a htod w", &e))?;
        let d_s = self
            .stream
            .clone_htod(s)
            .map_err(|e| driver_err("grad_a htod s", &e))?;
        let mut d_ga = self
            .stream
            .alloc_zeros::<f32>(m * k)
            .map_err(|e| driver_err("grad_a alloc", &e))?;
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let threads = THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (((m * k) as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_grad_a);
        launch
            .arg(&d_gy)
            .arg(&d_w)
            .arg(&d_s)
            .arg(&mut d_ga)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: signature `(const float* gy[M,N], const float* w[N,K], const float*
        // s[N], float* ga[M,K], int m, int n, int k)`; args pushed in that order; one
        // thread per gA element, guarded by `idx < m*k`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch grad_a", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_ga, ga)
            .map_err(|e| driver_err("grad_a dtoh", &e))?;
        Ok(())
    }

    /// Device `gW[n,k] = Σ_m gy[m,n]·s[n]·A[m,k]`. `gy`:[M,N], `a`:[M,K], `s`:[N], `gw`:[N,K].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    pub(crate) fn grad_w(
        &self,
        gy: &[f32],
        a: &[f32],
        s: &[f32],
        shape: GemmShape,
        gw: &mut [f32],
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        if gy.len() != m * n || a.len() != m * k || s.len() != n || gw.len() != n * k {
            return Err(BackendError::ShapeMismatch {
                expected: n * k,
                got: gw.len(),
            });
        }
        Self::check_grad_launch_bounds(m, n, k)?;
        if n * k == 0 {
            return Ok(());
        }
        let d_gy = self
            .stream
            .clone_htod(gy)
            .map_err(|e| driver_err("grad_w htod gy", &e))?;
        let d_a = self
            .stream
            .clone_htod(a)
            .map_err(|e| driver_err("grad_w htod a", &e))?;
        let d_s = self
            .stream
            .clone_htod(s)
            .map_err(|e| driver_err("grad_w htod s", &e))?;
        let mut d_gw = self
            .stream
            .alloc_zeros::<f32>(n * k)
            .map_err(|e| driver_err("grad_w alloc", &e))?;
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let threads = THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (((n * k) as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_grad_w);
        launch
            .arg(&d_gy)
            .arg(&d_a)
            .arg(&d_s)
            .arg(&mut d_gw)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: signature `(const float* gy[M,N], const float* a[M,K], const float*
        // s[N], float* gw[N,K], int m, int n, int k)`; args pushed in that order; one
        // thread per gW element, guarded by `idx < n*k`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch grad_w", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_gw, gw)
            .map_err(|e| driver_err("grad_w dtoh", &e))?;
        Ok(())
    }

    /// Device `gs[n] = Σ_m gy[m,n]·(Σ_k A[m,k]·W[n,k])`. `gy`:[M,N], `a`:[M,K], `w`:[N,K], `gs`:[N].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    pub(crate) fn grad_s(
        &self,
        gy: &[f32],
        a: &[f32],
        w: &[f32],
        shape: GemmShape,
        gs: &mut [f32],
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        if gy.len() != m * n || a.len() != m * k || w.len() != n * k || gs.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: gs.len(),
            });
        }
        Self::check_grad_launch_bounds(m, n, k)?;
        if n == 0 {
            return Ok(());
        }
        let d_gy = self
            .stream
            .clone_htod(gy)
            .map_err(|e| driver_err("grad_s htod gy", &e))?;
        let d_a = self
            .stream
            .clone_htod(a)
            .map_err(|e| driver_err("grad_s htod a", &e))?;
        let d_w = self
            .stream
            .clone_htod(w)
            .map_err(|e| driver_err("grad_s htod w", &e))?;
        let mut d_gs = self
            .stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| driver_err("grad_s alloc", &e))?;
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let threads = THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_grad_s);
        launch
            .arg(&d_gy)
            .arg(&d_a)
            .arg(&d_w)
            .arg(&mut d_gs)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: signature `(const float* gy[M,N], const float* a[M,K], const float*
        // w[N,K], float* gs[N], int m, int n, int k)`; args pushed in that order; one
        // thread per gs element, guarded by `ni < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch grad_s", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_gs, gs)
            .map_err(|e| driver_err("grad_s dtoh", &e))?;
        Ok(())
    }

    // ───────────────────────── device-resident training (plan 0043 P2) ─────────────────────────
    // The methods above round-trip host↔device per call (Phase 1). For the device-resident tape,
    // activations and gradients live in VRAM across the whole fwd+bwd step: upload the leaves ONCE,
    // chain the kernels below on the resident buffers (no per-op copies), download only the final
    // result. Each kernel is the SAME `train_grad.cu` code as its host-slice sibling, so the resident
    // path stays bit-exact vs the CPU tape.

    /// Upload a host slice to a resident device buffer (htod). Leaves of the device tape.
    ///
    /// # Errors
    /// Device failures via the cudarc mapping.
    // Test-exercised (`resident_matmul_chain_matches_cpu_tape`) until the `DeviceTape` wires these
    // resident primitives into the full model forward+backward (plan 0043 P2.5).
    #[allow(dead_code)]
    pub(crate) fn dev_upload(&self, host: &[f32]) -> Result<CudaSlice<f32>, BackendError> {
        self.stream
            .clone_htod(host)
            .map_err(|e| driver_err("dev_upload htod", &e))
    }

    pub(crate) fn dev_upload_i8(&self, host: &[i8]) -> Result<CudaSlice<i8>, BackendError> {
        self.stream
            .clone_htod(host)
            .map_err(|e| driver_err("dev_upload_i8 htod", &e))
    }

    pub(crate) fn dev_upload_u8(&self, host: &[u8]) -> Result<CudaSlice<u8>, BackendError> {
        self.stream
            .clone_htod(host)
            .map_err(|e| driver_err("dev_upload_u8 htod", &e))
    }

    /// Create the non-blocking transfer stream used by host-offloaded AdamW.
    /// This must happen before its persistent device slots are allocated so
    /// cudarc installs per-buffer event tracking for cross-stream ordering.
    pub(crate) fn offload_transfer_stream(&self) -> Result<Arc<CudaStream>, BackendError> {
        self.stream
            .context()
            .new_stream()
            .map_err(|e| driver_err("create host-offload transfer stream", &e))
    }

    /// Allocate initialized page-locked staging memory.
    #[allow(unsafe_code)]
    pub(crate) fn offload_alloc_pinned_zeros(
        &self,
        len: usize,
    ) -> Result<PinnedHostSlice<f32>, BackendError> {
        // SAFETY: every `f32` bit pattern is valid and the full allocation is
        // initialized immediately, before it can be observed by a copy.
        let mut pinned = unsafe { self.stream.context().alloc_pinned::<f32>(len) }
            .map_err(|e| driver_err("allocate host-offload pinned staging", &e))?;
        pinned
            .as_mut_slice()
            .map_err(|e| driver_err("initialize host-offload pinned staging", &e))?
            .fill(0.0);
        Ok(pinned)
    }

    /// Enqueue one logical pinned-host prefix on the transfer stream.
    pub(crate) fn offload_htod_prefix(
        &self,
        transfer: &Arc<CudaStream>,
        host: &mut PinnedHostSlice<f32>,
        len: usize,
        device: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        if transfer.context() != self.stream.context() || !self.same_context(device) {
            return Err(BackendError::InvalidInput(
                "host-offload transfer buffers belong to a different CUDA context".into(),
            ));
        }
        if len > device.len() {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: device.len(),
            });
        }
        let prefix = PinnedPrefix::new(host, len)?;
        transfer
            .memcpy_htod(&prefix, device)
            .map_err(|e| driver_err("enqueue host-offload htod", &e))
    }

    /// Enqueue one logical device prefix into page-locked host staging.
    pub(crate) fn offload_dtoh_prefix(
        &self,
        transfer: &Arc<CudaStream>,
        device: &CudaSlice<f32>,
        len: usize,
        host: &mut PinnedHostSlice<f32>,
    ) -> Result<(), BackendError> {
        if transfer.context() != self.stream.context() || !self.same_context(device) {
            return Err(BackendError::InvalidInput(
                "host-offload transfer buffers belong to a different CUDA context".into(),
            ));
        }
        if len > device.len() {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: device.len(),
            });
        }
        let source = device.slice(..len);
        let mut prefix = PinnedPrefix::new(host, len)?;
        transfer
            .memcpy_dtoh(&source, &mut prefix)
            .map_err(|e| driver_err("enqueue host-offload dtoh", &e))
    }

    /// Drain both streams before exposing updated host state.
    pub(crate) fn offload_synchronize(
        &self,
        transfer: &Arc<CudaStream>,
    ) -> Result<(), BackendError> {
        if transfer.context() != self.stream.context() {
            return Err(BackendError::InvalidInput(
                "host-offload transfer stream belongs to a different CUDA context".into(),
            ));
        }
        self.stream
            .synchronize()
            .map_err(|e| driver_err("synchronize host-offload compute stream", &e))?;
        transfer
            .synchronize()
            .map_err(|e| driver_err("synchronize host-offload transfer stream", &e))
    }

    /// Allocate a zeroed resident device buffer of `n` f32 (fresh activation / grad accumulator).
    ///
    /// # Errors
    /// Device failures via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn dev_alloc_zeros(&self, n: usize) -> Result<CudaSlice<f32>, BackendError> {
        self.stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| driver_err("dev_alloc_zeros", &e))
    }

    /// Allocate `n` zeroed signed int8 (Lever 5 int8-Adam first-moment codes).
    #[allow(dead_code)] // consumed by the DeviceTrainer int8 moment path
    pub(crate) fn dev_alloc_zeros_i8(&self, n: usize) -> Result<CudaSlice<i8>, BackendError> {
        self.stream
            .alloc_zeros::<i8>(n)
            .map_err(|e| driver_err("dev_alloc_zeros_i8", &e))
    }

    /// Allocate `n` zeroed unsigned int8 (Lever 5 int8-Adam sqrt-space second-moment codes).
    #[allow(dead_code)] // consumed by the DeviceTrainer int8 moment path
    pub(crate) fn dev_alloc_zeros_u8(&self, n: usize) -> Result<CudaSlice<u8>, BackendError> {
        self.stream
            .alloc_zeros::<u8>(n)
            .map_err(|e| driver_err("dev_alloc_zeros_u8", &e))
    }

    /// Download a resident device buffer to host (dtoh). The single copy at the end of the step.
    ///
    /// # Errors
    /// Device failures via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn dev_download(
        &self,
        d: &CudaSlice<f32>,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.stream
            .memcpy_dtoh(d, out)
            .map_err(|e| driver_err("dev_download dtoh", &e))
    }

    pub(crate) fn dev_download_i8(
        &self,
        device: &CudaSlice<i8>,
        output: &mut [i8],
    ) -> Result<(), BackendError> {
        self.stream
            .memcpy_dtoh(device, output)
            .map_err(|e| driver_err("dev_download_i8 dtoh", &e))
    }

    pub(crate) fn dev_download_u8(
        &self,
        device: &CudaSlice<u8>,
        output: &mut [u8],
    ) -> Result<(), BackendError> {
        self.stream
            .memcpy_dtoh(device, output)
            .map_err(|e| driver_err("dev_download_u8 dtoh", &e))
    }

    /// Whether `buffer` belongs to this backend's CUDA context. Context value
    /// equality deliberately permits a different stream (or backend handle)
    /// retaining the same primary context.
    pub(crate) fn same_context<T>(&self, buffer: &CudaSlice<T>) -> bool {
        self.stream.context() == buffer.context()
    }

    /// The backend stream used to join an NCCL communicator. Keeping this
    /// accessor crate-private prevents callers from bypassing the backend's
    /// stream ordering while allowing the sibling NCCL module to enqueue
    /// collectives directly against resident training buffers.
    #[cfg(feature = "nccl")]
    pub(crate) fn nccl_stream(&self) -> Arc<CudaStream> {
        Arc::clone(&self.stream)
    }

    #[cfg(test)]
    pub(crate) fn dev_synchronize(&self) -> Result<(), BackendError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_err("synchronize resident training stream", &e))
    }

    #[cfg(test)]
    pub(crate) fn dev_name(&self) -> &str {
        &self.device_name
    }

    pub(crate) const fn cuda_driver_version(&self) -> u32 {
        self.cuda_version
    }

    /// Greedy multi-plane SALT reconstruction on resident f32 buffers, matching
    /// [`tritium_train::ops::ste::salt_quantize_forward`]. Scale reduction is
    /// sequential within each row; rows execute independently in parallel.
    /// `d_residual` is caller-owned scratch and is fully overwritten.
    ///
    /// # Errors
    /// [`BackendError::InvalidInput`] for unsupported plane counts or dimensions;
    /// [`BackendError::ShapeMismatch`] for undersized buffers; device failures
    /// through the cudarc mapping.
    #[allow(dead_code)] // kernel parity gate lands before DeviceTrainer wiring
    pub(crate) fn salt_quantize_forward_dev(
        &self,
        d_master: &CudaSlice<f32>,
        d_residual: &mut CudaSlice<f32>,
        d_quantized: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        planes: usize,
    ) -> Result<(), BackendError> {
        // Pure ternary: alpha 0 leaves the reconstruction bit-identical to the pre-Sherry kernel.
        self.salt_quantize_forward_sherry_dev(
            d_master,
            d_residual,
            d_quantized,
            rows,
            cols,
            planes,
            0.0,
        )
    }

    /// [`salt_quantize_forward_dev`](Self::salt_quantize_forward_dev) with the **Sherry** annealed fp
    /// residual: the reconstruction is `(1-alpha)*Q + alpha*master`, so training can start near the
    /// smooth fp landscape and anneal to pure ternary. `alpha == 0` is the plain path, bit-for-bit.
    /// Mirrors `tritium_train::ops::ste::salt_quantize_forward_sherry`.
    ///
    /// # Errors
    /// [`BackendError`] on a bad plane count, a shape overflow, an undersized buffer, or a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn salt_quantize_forward_sherry_dev(
        &self,
        d_master: &CudaSlice<f32>,
        d_residual: &mut CudaSlice<f32>,
        d_quantized: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        planes: usize,
        sherry_alpha: f32,
    ) -> Result<(), BackendError> {
        if !(1..=3).contains(&planes) {
            return Err(BackendError::InvalidInput(format!(
                "SALT plane count must be in 1..=3, got {planes}"
            )));
        }
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("SALT shape overflows usize".into()))?;
        let rows_i = i32::try_from(rows)
            .map_err(|_| BackendError::InvalidInput("SALT rows exceed i32::MAX".into()))?;
        let cols_i = i32::try_from(cols)
            .map_err(|_| BackendError::InvalidInput("SALT cols exceed i32::MAX".into()))?;
        let planes_i = i32::try_from(planes)
            .map_err(|_| BackendError::InvalidInput("SALT planes exceed i32::MAX".into()))?;
        if d_master.len() < len || d_residual.len() < len || d_quantized.len() < len {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: d_master.len().min(d_residual.len()).min(d_quantized.len()),
            });
        }
        if len == 0 {
            return Ok(());
        }

        let mut launch = self.stream.launch_builder(&self.func_salt_quantize_fwd);
        launch
            .arg(d_master)
            .arg(d_residual)
            .arg(d_quantized)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&planes_i)
            .arg(&sherry_alpha);
        // SAFETY: kernel receives three buffers of at least rows*cols and one
        // thread per row; all dimensions fit its signed 32-bit ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch salt_quantize_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Contract-preserving SALT reconstruction with one row of reusable scratch.
    pub(crate) fn salt_quantize_forward_bounded_dev(
        &self,
        master: &CudaSlice<f32>,
        residual: &mut CudaSlice<f32>,
        quantized: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        planes: usize,
    ) -> Result<(), BackendError> {
        if !(1..=64).contains(&planes) {
            return Err(BackendError::InvalidInput(format!(
                "SALT plane count must be in 1..=64, got {planes}"
            )));
        }
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("SALT shape overflows usize".into()))?;
        let rows = i32::try_from(rows)
            .map_err(|_| BackendError::InvalidInput("SALT rows exceed i32::MAX".into()))?;
        let cols_i = i32::try_from(cols)
            .map_err(|_| BackendError::InvalidInput("SALT cols exceed i32::MAX".into()))?;
        let planes = i32::try_from(planes)
            .map_err(|_| BackendError::InvalidInput("SALT planes exceed i32::MAX".into()))?;
        if master.len() < len || residual.len() < cols || quantized.len() < len {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: master.len().min(quantized.len()),
            });
        }
        if len == 0 {
            return Ok(());
        }
        let mut launch = self.stream.launch_builder(&self.func_salt_bounded_fwd);
        launch
            .arg(master)
            .arg(residual)
            .arg(quantized)
            .arg(&rows)
            .arg(&cols_i)
            .arg(&planes);
        #[allow(unsafe_code)]
        // SAFETY: validated full input/output spans and one-row scratch; exactly one thread launched.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch salt_quantize_forward_bounded_dev", &e))?;
        }
        Ok(())
    }

    /// Quantize a resident latent master into compact training-only SALT planes.
    /// The returned handle owns plane-major TQ2-addressed codes and external f32
    /// per-row scales; `d_residual` is reusable caller-owned scratch.
    ///
    /// # Errors
    /// Invalid plane counts, dimensions, cross-context buffers, allocation or
    /// launch failures, and undersized master/scratch buffers are typed errors.
    #[allow(dead_code)] // Track D gate precedes DeviceTape's SaltMatmul wiring
    pub(crate) fn pack_training_salt(
        &self,
        d_master: &CudaSlice<f32>,
        d_residual: &mut CudaSlice<f32>,
        n: usize,
        k: usize,
        planes: usize,
    ) -> Result<TrainingSaltLinear, BackendError> {
        if !(1..=3).contains(&planes) {
            return Err(BackendError::InvalidInput(format!(
                "SALT plane count must be in 1..=3, got {planes}"
            )));
        }
        Self::check_grad_launch_bounds(1, n, k)?;
        if !self.same_context(d_master) || !self.same_context(d_residual) {
            return Err(BackendError::InvalidInput(
                "SALT pack buffer belongs to a different CUDA context".into(),
            ));
        }
        let dense_len = n
            .checked_mul(k)
            .ok_or_else(|| BackendError::InvalidInput("SALT shape overflows usize".into()))?;
        if d_master.len() < dense_len || d_residual.len() < dense_len {
            return Err(BackendError::ShapeMismatch {
                expected: dense_len,
                got: d_master.len().min(d_residual.len()),
            });
        }
        let row_bytes = k
            .div_ceil(TRAINING_SALT_QK)
            .checked_mul(TRAINING_SALT_QS_BYTES)
            .ok_or_else(|| BackendError::InvalidInput("SALT row bytes overflow usize".into()))?;
        let packed_len = planes
            .checked_mul(n)
            .and_then(|v| v.checked_mul(row_bytes))
            .ok_or_else(|| BackendError::InvalidInput("SALT packed bytes overflow usize".into()))?;
        let group_size = k;
        let groups_per_row = 1;
        let scale_len = planes
            .checked_mul(n)
            .and_then(|value| value.checked_mul(groups_per_row))
            .ok_or_else(|| BackendError::InvalidInput("SALT scale count overflows usize".into()))?;
        let codes = self
            .stream
            .alloc_zeros::<u8>(packed_len)
            .map_err(|e| driver_err("alloc compact SALT codes", &e))?;
        let scales = self
            .stream
            .alloc_zeros::<f32>(scale_len)
            .map_err(|e| driver_err("alloc compact SALT scales", &e))?;
        let mut weight = TrainingSaltLinear {
            codes,
            scales,
            n,
            k,
            row_bytes,
            planes,
            group_size,
            groups_per_row,
        };
        self.repack_training_salt(d_master, d_residual, &mut weight)?;
        Ok(weight)
    }

    /// Upload an already-projected compact SALT snapshot without a dense master.
    pub(crate) fn upload_training_salt_snapshot(
        &self,
        codes: &[u8],
        scales: &[f32],
        n: usize,
        k: usize,
        planes: usize,
        group_size: usize,
    ) -> Result<TrainingSaltLinear, BackendError> {
        if !(1..=3).contains(&planes) || n == 0 || k == 0 || group_size == 0 {
            return Err(BackendError::InvalidInput(
                "compact SALT geometry requires nonzero dimensions/group size and 1..=3 planes"
                    .into(),
            ));
        }
        Self::check_grad_launch_bounds(1, n, k)?;
        let row_bytes = k
            .div_ceil(TRAINING_SALT_QK)
            .checked_mul(TRAINING_SALT_QS_BYTES)
            .ok_or_else(|| BackendError::InvalidInput("SALT row bytes overflow usize".into()))?;
        let groups_per_row = k.div_ceil(group_size);
        let expected_codes = planes
            .checked_mul(n)
            .and_then(|value| value.checked_mul(row_bytes))
            .ok_or_else(|| BackendError::InvalidInput("SALT packed bytes overflow usize".into()))?;
        let expected_scales = planes
            .checked_mul(n)
            .and_then(|value| value.checked_mul(groups_per_row))
            .ok_or_else(|| BackendError::InvalidInput("SALT scale count overflows usize".into()))?;
        if codes.len() != expected_codes {
            return Err(BackendError::ShapeMismatch {
                expected: expected_codes,
                got: codes.len(),
            });
        }
        if scales.len() != expected_scales {
            return Err(BackendError::ShapeMismatch {
                expected: expected_scales,
                got: scales.len(),
            });
        }
        if scales
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(BackendError::InvalidInput(
                "compact SALT scales must be finite and nonnegative".into(),
            ));
        }
        let codes = self.stream.clone_htod(codes).map_err(|error| {
            alloc_or_backend("upload compact SALT codes", &error, expected_codes)
        })?;
        let scale_bytes = expected_scales
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or_else(|| BackendError::InvalidInput("SALT scale bytes overflow usize".into()))?;
        let scales = self
            .stream
            .clone_htod(scales)
            .map_err(|error| alloc_or_backend("upload compact SALT scales", &error, scale_bytes))?;
        let weight = TrainingSaltLinear {
            codes,
            scales,
            n,
            k,
            row_bytes,
            planes,
            group_size,
            groups_per_row,
        };
        self.validate_training_salt(&weight)?;
        Ok(weight)
    }

    /// Refresh an existing compact SALT handle after its latent master changes.
    /// No allocation occurs; code and scale buffers are overwritten in place.
    ///
    /// # Errors
    /// Shape/context violations and device launch failures are typed errors.
    #[allow(dead_code)] // Track D gate precedes DeviceTrainer's step wiring
    pub(crate) fn repack_training_salt(
        &self,
        d_master: &CudaSlice<f32>,
        d_residual: &mut CudaSlice<f32>,
        weight: &mut TrainingSaltLinear,
    ) -> Result<(), BackendError> {
        Self::check_grad_launch_bounds(1, weight.n, weight.k)?;
        self.validate_training_salt(weight)?;
        if !self.same_context(d_master) || !self.same_context(d_residual) {
            return Err(BackendError::InvalidInput(
                "SALT pack buffer belongs to a different CUDA context".into(),
            ));
        }
        let dense_len = weight.n * weight.k;
        if d_master.len() < dense_len || d_residual.len() < dense_len {
            return Err(BackendError::ShapeMismatch {
                expected: dense_len,
                got: d_master.len().min(d_residual.len()),
            });
        }
        if dense_len == 0 {
            return Ok(());
        }
        let dims = weight.kernel_dims(1)?;
        let mut launch = self.stream.launch_builder(&self.func_salt_pack_training);
        launch
            .arg(d_master)
            .arg(d_residual)
            .arg(&mut weight.codes)
            .arg(&mut weight.scales)
            .arg(&dims.rows)
            .arg(&dims.cols)
            .arg(&dims.planes)
            .arg(&dims.row_bytes)
            .arg(&dims.group_size)
            .arg(&dims.groups_per_row);
        // SAFETY: one thread owns each row; all flat products and scalar
        // dimensions were checked, and every buffer covers the full shape.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(weight.n))
                .map_err(|e| driver_err("launch salt_pack_training", &e))?;
        }
        Ok(())
    }

    /// Exact packed SALT forward. It reconstructs one weight in plane order,
    /// then contracts in K order, matching dense SALT materialization without
    /// allocating a dense `[N,K]` buffer.
    ///
    /// # Errors
    /// Shape/context violations and device launch failures are typed errors.
    pub(crate) fn training_salt_forward(
        &self,
        d_a: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_y: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_forward_impl(d_a, weight, m, d_y, TrainingSaltDispatch::Exact)
    }

    /// Plane-order packed SALT forward optimized for throughput. This may
    /// differ from dense-order arithmetic by ordinary f32 reassociation.
    pub(crate) fn training_salt_forward_fast(
        &self,
        d_a: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_y: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_forward_impl(d_a, weight, m, d_y, TrainingSaltDispatch::Fast)
    }

    /// Scalar dense-order oracle for the shared-memory exact kernel.
    #[cfg(test)]
    pub(crate) fn training_salt_forward_exact_scalar(
        &self,
        d_a: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_y: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_forward_impl(d_a, weight, m, d_y, TrainingSaltDispatch::ScalarExact)
    }

    #[cfg(test)]
    pub(crate) fn training_salt_forward_scalar(
        &self,
        d_a: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_y: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_forward_impl(d_a, weight, m, d_y, TrainingSaltDispatch::ScalarFast)
    }

    pub(super) fn training_salt_forward_tiled_supported(m: usize, n: usize, k: usize) -> bool {
        // Four M rows amortize the cooperative activation/code load. Keep
        // skinny and sub-block contractions on the scalar oracle.
        m >= TRAINING_SALT_TILE_M as usize && n >= TRAINING_SALT_TILE_X as usize && k >= 256
    }

    pub(super) fn training_salt_forward_exact_tiled_supported(
        _m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        // Cooperative reconstruction wins once K spans half a reduction tile
        // and either N fills a warp or the long K reduction amortizes a tail
        // block. Tiny contractions retain the scalar oracle.
        k >= TRAINING_SALT_TILE_X as usize && (n >= TRAINING_SALT_TILE_X as usize || k >= 256)
    }

    fn training_salt_forward_impl(
        &self,
        d_a: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_y: &mut CudaSlice<f32>,
        dispatch: TrainingSaltDispatch,
    ) -> Result<(), BackendError> {
        Self::check_grad_launch_bounds(m, weight.n, weight.k)?;
        self.validate_training_salt(weight)?;
        if !self.same_context(d_a) || !self.same_context(d_y) {
            return Err(BackendError::InvalidInput(
                "SALT forward buffer belongs to a different CUDA context".into(),
            ));
        }
        let act_len = m * weight.k;
        let out_len = m * weight.n;
        if d_a.len() < act_len || d_y.len() < out_len {
            return Err(BackendError::ShapeMismatch {
                expected: if d_a.len() < act_len {
                    act_len
                } else {
                    out_len
                },
                got: if d_a.len() < act_len {
                    d_a.len()
                } else {
                    d_y.len()
                },
            });
        }
        if out_len == 0 {
            return Ok(());
        }
        let dims = weight.kernel_dims(m)?;
        let use_exact = matches!(
            dispatch,
            TrainingSaltDispatch::Exact | TrainingSaltDispatch::ScalarExact
        );
        let use_exact_tiled = matches!(dispatch, TrainingSaltDispatch::Exact)
            && Self::training_salt_forward_exact_tiled_supported(m, weight.n, weight.k);
        let use_fast_tiled = matches!(dispatch, TrainingSaltDispatch::Fast)
            && Self::training_salt_forward_tiled_supported(m, weight.n, weight.k);
        let function = if use_exact_tiled {
            &self.func_salt_training_forward_exact_tiled
        } else if use_exact {
            &self.func_salt_training_forward_exact
        } else if use_fast_tiled {
            &self.func_salt_training_forward_tiled
        } else {
            &self.func_salt_training_forward
        };
        let cfg = if use_exact_tiled || use_fast_tiled {
            let tile_m = if use_exact_tiled {
                TRAINING_SALT_EXACT_TILE_M
            } else {
                TRAINING_SALT_TILE_M
            };
            LaunchConfig {
                grid_dim: (
                    (weight.n as u32).div_ceil(TRAINING_SALT_TILE_X),
                    (m as u32).div_ceil(tile_m),
                    1,
                ),
                block_dim: (TRAINING_SALT_TILE_X, tile_m, 1),
                shared_mem_bytes: 0,
            }
        } else {
            Self::elementwise_cfg(out_len)
        };
        let mut launch = self.stream.launch_builder(function);
        launch
            .arg(d_a)
            .arg(&weight.codes)
            .arg(&weight.scales)
            .arg(d_y)
            .arg(&dims.batch)
            .arg(&dims.rows)
            .arg(&dims.cols)
            .arg(&dims.planes)
            .arg(&dims.row_bytes)
            .arg(&dims.group_size)
            .arg(&dims.groups_per_row);
        // SAFETY: validated handle/input/output buffers cover MxK, packed
        // TxNxrow_bytes, TxN and MxN; flat indices fit the kernel ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch.launch(cfg).map_err(|e| {
                driver_err(
                    if use_exact_tiled {
                        "launch salt_training_forward_exact_tiled"
                    } else if use_exact {
                        "launch salt_training_forward_exact"
                    } else if use_fast_tiled {
                        "launch salt_training_forward_tiled"
                    } else {
                        "launch salt_training_forward"
                    },
                    &e,
                )
            })?;
        }
        Ok(())
    }

    /// Exact activation VJP through packed SALT planes. Each weight is
    /// reconstructed in plane order before the N-order contraction. The
    /// latent-master weight gradient remains the ordinary fp STE path and is
    /// intentionally not stored in this packed handle.
    ///
    /// # Errors
    /// Shape/context violations and device launch failures are typed errors.
    pub(crate) fn training_salt_grad_a(
        &self,
        d_gy: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_ga: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_grad_a_impl(d_gy, weight, m, d_ga, TrainingSaltDispatch::Exact)
    }

    /// Plane-order packed SALT activation VJP optimized for throughput. This
    /// may differ from dense-order arithmetic by ordinary f32 reassociation.
    pub(crate) fn training_salt_grad_a_fast(
        &self,
        d_gy: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_ga: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_grad_a_impl(d_gy, weight, m, d_ga, TrainingSaltDispatch::Fast)
    }

    /// Scalar dense-order oracle for the shared-memory exact kernel.
    #[cfg(test)]
    pub(crate) fn training_salt_grad_a_exact_scalar(
        &self,
        d_gy: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_ga: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_grad_a_impl(d_gy, weight, m, d_ga, TrainingSaltDispatch::ScalarExact)
    }

    #[cfg(test)]
    pub(crate) fn training_salt_grad_a_scalar(
        &self,
        d_gy: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_ga: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        self.training_salt_grad_a_impl(d_gy, weight, m, d_ga, TrainingSaltDispatch::ScalarFast)
    }

    pub(super) fn training_salt_grad_a_tiled_supported(m: usize, n: usize, k: usize) -> bool {
        m >= TRAINING_SALT_TILE_M as usize && n >= TRAINING_SALT_TILE_X as usize && k >= 128
    }

    pub(super) fn training_salt_grad_a_exact_tiled_supported(
        _m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        n >= TRAINING_SALT_TILE_X as usize && k >= TRAINING_SALT_TILE_X as usize
    }

    fn training_salt_grad_a_impl(
        &self,
        d_gy: &CudaSlice<f32>,
        weight: &TrainingSaltLinear,
        m: usize,
        d_ga: &mut CudaSlice<f32>,
        dispatch: TrainingSaltDispatch,
    ) -> Result<(), BackendError> {
        Self::check_grad_launch_bounds(m, weight.n, weight.k)?;
        self.validate_training_salt(weight)?;
        if !self.same_context(d_gy) || !self.same_context(d_ga) {
            return Err(BackendError::InvalidInput(
                "SALT grad_a buffer belongs to a different CUDA context".into(),
            ));
        }
        let gy_len = m * weight.n;
        let ga_len = m * weight.k;
        if d_gy.len() < gy_len || d_ga.len() < ga_len {
            return Err(BackendError::ShapeMismatch {
                expected: if d_gy.len() < gy_len { gy_len } else { ga_len },
                got: if d_gy.len() < gy_len {
                    d_gy.len()
                } else {
                    d_ga.len()
                },
            });
        }
        if ga_len == 0 {
            return Ok(());
        }
        let dims = weight.kernel_dims(m)?;
        let use_exact = matches!(
            dispatch,
            TrainingSaltDispatch::Exact | TrainingSaltDispatch::ScalarExact
        );
        let use_exact_tiled = matches!(dispatch, TrainingSaltDispatch::Exact)
            && Self::training_salt_grad_a_exact_tiled_supported(m, weight.n, weight.k);
        let use_fast_tiled = matches!(dispatch, TrainingSaltDispatch::Fast)
            && Self::training_salt_grad_a_tiled_supported(m, weight.n, weight.k);
        let function = if use_exact_tiled {
            &self.func_salt_training_grad_a_exact_tiled
        } else if use_exact {
            &self.func_salt_training_grad_a_exact
        } else if use_fast_tiled {
            &self.func_salt_training_grad_a_tiled
        } else {
            &self.func_salt_training_grad_a
        };
        let cfg = if use_exact_tiled || use_fast_tiled {
            let tile_m = if use_exact_tiled {
                TRAINING_SALT_EXACT_TILE_M
            } else {
                TRAINING_SALT_TILE_M
            };
            LaunchConfig {
                grid_dim: (
                    (weight.k as u32).div_ceil(TRAINING_SALT_TILE_X),
                    (m as u32).div_ceil(tile_m),
                    1,
                ),
                block_dim: (TRAINING_SALT_TILE_X, tile_m, 1),
                shared_mem_bytes: 0,
            }
        } else {
            Self::elementwise_cfg(ga_len)
        };
        let mut launch = self.stream.launch_builder(function);
        launch
            .arg(d_gy)
            .arg(&weight.codes)
            .arg(&weight.scales)
            .arg(d_ga)
            .arg(&dims.batch)
            .arg(&dims.rows)
            .arg(&dims.cols)
            .arg(&dims.planes)
            .arg(&dims.row_bytes)
            .arg(&dims.group_size)
            .arg(&dims.groups_per_row);
        // SAFETY: validated buffers cover MxN, packed TxNxrow_bytes, TxN and
        // MxK; one thread writes each activation-gradient element.
        #[allow(unsafe_code)]
        unsafe {
            launch.launch(cfg).map_err(|e| {
                driver_err(
                    if use_exact_tiled {
                        "launch salt_training_grad_a_exact_tiled"
                    } else if use_exact {
                        "launch salt_training_grad_a_exact"
                    } else if use_fast_tiled {
                        "launch salt_training_grad_a_tiled"
                    } else {
                        "launch salt_training_grad_a"
                    },
                    &e,
                )
            })?;
        }
        Ok(())
    }

    /// Gather token rows directly from compact training SALT planes. Token ids
    /// must already have been host-validated against `weight.rows()`; the
    /// kernel retains a defensive bounds guard before any packed-row read.
    ///
    /// # Errors
    /// Shape/context violations and device launch failures are typed errors.
    pub(crate) fn training_salt_embed_forward(
        &self,
        weight: &TrainingSaltLinear,
        d_tokens: &CudaSlice<i32>,
        seq: usize,
        d_out: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        Self::check_grad_launch_bounds(seq, weight.n, weight.k)?;
        self.validate_training_salt(weight)?;
        if !self.same_context(d_tokens) || !self.same_context(d_out) {
            return Err(BackendError::InvalidInput(
                "SALT embedding buffer belongs to a different CUDA context".into(),
            ));
        }
        let out_len = seq.checked_mul(weight.k).ok_or_else(|| {
            BackendError::InvalidInput("SALT embedding shape overflows usize".into())
        })?;
        if d_tokens.len() < seq || d_out.len() < out_len {
            return Err(BackendError::ShapeMismatch {
                expected: if d_tokens.len() < seq { seq } else { out_len },
                got: if d_tokens.len() < seq {
                    d_tokens.len()
                } else {
                    d_out.len()
                },
            });
        }
        if out_len == 0 {
            return Ok(());
        }
        let dims = weight.kernel_dims(seq)?;
        let mut launch = self.stream.launch_builder(&self.func_salt_training_embed);
        launch
            .arg(&weight.codes)
            .arg(&weight.scales)
            .arg(d_tokens)
            .arg(d_out)
            .arg(&dims.batch)
            .arg(&dims.rows)
            .arg(&dims.cols)
            .arg(&dims.planes)
            .arg(&dims.row_bytes)
            .arg(&dims.group_size)
            .arg(&dims.groups_per_row);
        // SAFETY: validated buffers cover the packed handle, seq token ids and
        // seq*dim outputs; the kernel guards each token before row addressing.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(out_len))
                .map_err(|e| driver_err("launch salt_training_embed_gather", &e))?;
        }
        Ok(())
    }

    fn validate_training_salt(&self, weight: &TrainingSaltLinear) -> Result<(), BackendError> {
        if !self.same_context(&weight.codes) || !self.same_context(&weight.scales) {
            return Err(BackendError::InvalidInput(
                "packed SALT handle belongs to a different CUDA context".into(),
            ));
        }
        let expected_row_bytes = weight
            .k
            .div_ceil(TRAINING_SALT_QK)
            .checked_mul(TRAINING_SALT_QS_BYTES)
            .ok_or_else(|| BackendError::InvalidInput("SALT row bytes overflow usize".into()))?;
        let expected_codes = weight
            .planes
            .checked_mul(weight.n)
            .and_then(|v| v.checked_mul(expected_row_bytes))
            .ok_or_else(|| BackendError::InvalidInput("SALT packed bytes overflow usize".into()))?;
        let expected_groups = if weight.group_size == 0 {
            0
        } else {
            weight.k.div_ceil(weight.group_size)
        };
        let expected_scales = weight
            .planes
            .checked_mul(weight.n)
            .and_then(|value| value.checked_mul(expected_groups))
            .ok_or_else(|| BackendError::InvalidInput("SALT scale count overflows usize".into()))?;
        if !(1..=3).contains(&weight.planes)
            || weight.group_size == 0
            || weight.groups_per_row != expected_groups
            || weight.row_bytes != expected_row_bytes
            || weight.codes.len() != expected_codes
            || weight.scales.len() != expected_scales
        {
            return Err(BackendError::InvalidInput(
                "packed SALT handle metadata does not match its buffers".into(),
            ));
        }
        Ok(())
    }

    /// Apply one fused AdamW update to resident parameter and moment buffers.
    /// Bias-correction scalars are computed on the host with the CPU optimizer's
    /// exact `powi`/saturating-step contract; the kernel only performs the
    /// independent element updates in matching operation order.
    ///
    /// # Errors
    /// [`BackendError::InvalidInput`] when `step == 0` or the element count
    /// exceeds the kernel ABI; [`BackendError::ShapeMismatch`] when buffer
    /// lengths differ; device failures through the cudarc mapping.
    #[allow(dead_code)] // kernel parity gate lands before DeviceTrainer wiring
    pub(crate) fn adamw_step_dev(
        &self,
        d_param: &mut CudaSlice<f32>,
        d_grad: &CudaSlice<f32>,
        d_m: &mut CudaSlice<f32>,
        d_v: &mut CudaSlice<f32>,
        step: u64,
        opt: &tritium_train::AdamW,
    ) -> Result<(), BackendError> {
        if step == 0 {
            return Err(BackendError::InvalidInput(
                "AdamW step index is 1-based".into(),
            ));
        }
        let len = d_param.len();
        for got in [d_grad.len(), d_m.len(), d_v.len()] {
            if got != len {
                return Err(BackendError::ShapeMismatch { expected: len, got });
            }
        }
        if len == 0 {
            return Ok(());
        }
        let len_i = i32::try_from(len)
            .map_err(|_| BackendError::InvalidInput("AdamW length exceeds i32::MAX".into()))?;
        let exp = i32::try_from(step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - opt.beta1.powi(exp);
        let bc2 = 1.0 - opt.beta2.powi(exp);
        let shrink = 1.0 - opt.lr * opt.weight_decay;
        let one_minus_beta1 = 1.0 - opt.beta1;
        let one_minus_beta2 = 1.0 - opt.beta2;

        let mut launch = self.stream.launch_builder(&self.func_adamw_step);
        launch
            .arg(d_param)
            .arg(d_grad)
            .arg(d_m)
            .arg(d_v)
            .arg(&len_i)
            .arg(&opt.lr)
            .arg(&opt.beta1)
            .arg(&opt.beta2)
            .arg(&one_minus_beta1)
            .arg(&one_minus_beta2)
            .arg(&bc1)
            .arg(&bc2)
            .arg(&opt.eps)
            .arg(&shrink);
        // SAFETY: every device buffer has exactly `len` elements and every
        // scalar matches the kernel ABI; one thread owns one element.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(len))
                .map_err(|e| driver_err("launch adamw_step_dev", &e))?;
        }
        Ok(())
    }

    /// Apply one cautious AdamW update with resident masked-update scratch.
    pub(crate) fn cautious_adamw_step_dev(
        &self,
        parameter: &mut CudaSlice<f32>,
        gradient: &CudaSlice<f32>,
        moment1: &mut CudaSlice<f32>,
        moment2: &mut CudaSlice<f32>,
        step: u64,
        optimizer: &tritium_train::AdamW,
    ) -> Result<(), BackendError> {
        if step == 0 {
            return Err(BackendError::InvalidInput(
                "cautious AdamW step index is 1-based".into(),
            ));
        }
        let len = parameter.len();
        for got in [gradient.len(), moment1.len(), moment2.len()] {
            if got != len {
                return Err(BackendError::ShapeMismatch { expected: len, got });
            }
        }
        if len == 0 {
            return Ok(());
        }
        let len_i = i32::try_from(len).map_err(|_| {
            BackendError::InvalidInput("cautious AdamW length exceeds i32::MAX".into())
        })?;
        let exponent = i32::try_from(step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - optimizer.beta1.powi(exponent);
        let bc2 = 1.0 - optimizer.beta2.powi(exponent);
        let shrink = 1.0 - optimizer.lr * optimizer.weight_decay;
        let one_minus_beta1 = 1.0 - optimizer.beta1;
        let one_minus_beta2 = 1.0 - optimizer.beta2;
        let mut update = self
            .stream
            .alloc_zeros::<f32>(len)
            .map_err(|e| driver_err("allocate cautious AdamW update", &e))?;
        let mut aligned = self
            .stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| driver_err("allocate cautious AdamW aligned count", &e))?;
        let mut prepare = self
            .stream
            .launch_builder(&self.func_cautious_adamw_prepare);
        prepare
            .arg(gradient)
            .arg(moment1)
            .arg(moment2)
            .arg(&mut update)
            .arg(&mut aligned)
            .arg(&len_i)
            .arg(&optimizer.beta1)
            .arg(&optimizer.beta2)
            .arg(&one_minus_beta1)
            .arg(&one_minus_beta2)
            .arg(&bc1)
            .arg(&bc2)
            .arg(&optimizer.eps);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; prepare owns one element and atomically counts aligned updates.
        unsafe {
            prepare
                .launch(Self::elementwise_cfg(len))
                .map_err(|e| driver_err("launch cautious_adamw_prepare", &e))?;
        }
        let mut apply = self.stream.launch_builder(&self.func_cautious_adamw_apply);
        apply
            .arg(parameter)
            .arg(&update)
            .arg(&aligned)
            .arg(&len_i)
            .arg(&optimizer.lr)
            .arg(&shrink);
        #[allow(unsafe_code)]
        // SAFETY: same stream orders count completion before apply; validated parameter/update spans.
        unsafe {
            apply
                .launch(Self::elementwise_cfg(len))
                .map_err(|e| driver_err("launch cautious_adamw_apply", &e))?;
        }
        Ok(())
    }

    /// Apply one deterministic Muon step using global resident work buffers.
    pub(crate) fn muon_step_portable_dev(
        &self,
        parameter: &mut CudaSlice<f32>,
        gradient: &CudaSlice<f32>,
        momentum: &mut CudaSlice<f32>,
        optimizer: &tritium_train::Muon,
    ) -> Result<(), BackendError> {
        let len = optimizer
            .rows
            .checked_mul(optimizer.cols)
            .ok_or_else(|| BackendError::InvalidInput("Muon shape overflows usize".into()))?;
        for got in [parameter.len(), gradient.len(), momentum.len()] {
            if got != len {
                return Err(BackendError::ShapeMismatch { expected: len, got });
            }
        }
        if len == 0 {
            return Ok(());
        }
        let rows = i32::try_from(optimizer.rows)
            .map_err(|_| BackendError::InvalidInput("Muon rows exceed i32::MAX".into()))?;
        let cols = i32::try_from(optimizer.cols)
            .map_err(|_| BackendError::InvalidInput("Muon cols exceed i32::MAX".into()))?;
        let steps = i32::try_from(optimizer.ns_steps)
            .map_err(|_| BackendError::InvalidInput("Muon steps exceed i32::MAX".into()))?;
        let gram_len = optimizer
            .rows
            .min(optimizer.cols)
            .checked_pow(2)
            .ok_or_else(|| BackendError::InvalidInput("Muon Gram shape overflows usize".into()))?;
        let mut x = self
            .stream
            .alloc_zeros::<f32>(len)
            .map_err(|e| driver_err("allocate Muon x", &e))?;
        let mut xt = self
            .stream
            .alloc_zeros::<f32>(len)
            .map_err(|e| driver_err("allocate Muon transpose", &e))?;
        let mut bx = self
            .stream
            .alloc_zeros::<f32>(len)
            .map_err(|e| driver_err("allocate Muon product", &e))?;
        let mut gram = self
            .stream
            .alloc_zeros::<f32>(gram_len)
            .map_err(|e| driver_err("allocate Muon Gram", &e))?;
        let mut gram2 = self
            .stream
            .alloc_zeros::<f32>(gram_len)
            .map_err(|e| driver_err("allocate Muon Gram square", &e))?;
        let mut bmat = self
            .stream
            .alloc_zeros::<f32>(gram_len)
            .map_err(|e| driver_err("allocate Muon B", &e))?;
        let scale = optimizer.lr * (optimizer.rows.max(optimizer.cols) as f32).sqrt();
        let shrink = 1.0 - optimizer.lr * optimizer.weight_decay;
        let mut launch = self.stream.launch_builder(&self.func_muon_step);
        launch
            .arg(parameter)
            .arg(gradient)
            .arg(momentum)
            .arg(&mut x)
            .arg(&mut xt)
            .arg(&mut bx)
            .arg(&mut gram)
            .arg(&mut gram2)
            .arg(&mut bmat)
            .arg(&rows)
            .arg(&cols)
            .arg(&steps)
            .arg(&optimizer.momentum)
            .arg(&scale)
            .arg(&shrink);
        #[allow(unsafe_code)]
        // SAFETY: validated resident spans and exact scratch geometry; serial deterministic kernel.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch muon_step", &e))?;
        }
        Ok(())
    }

    pub(crate) fn conv1d_forward_portable_dev(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        result: &mut CudaSlice<f32>,
        config: &tritium_train::ops::conv1d::Conv1dCfg,
        l_out: usize,
    ) -> Result<(), BackendError> {
        let input_len = config.batch * config.c_in * config.l_in;
        let weight_len = config.c_out * config.c_in_pg() * config.k;
        let output_len = config.batch * config.c_out * l_out;
        if x.len() != input_len
            || weight.len() != weight_len
            || scale.len() != config.c_out
            || result.len() != output_len
        {
            return Err(BackendError::ShapeMismatch {
                expected: output_len,
                got: result.len(),
            });
        }
        let geometry = conv1d_kernel_geometry(config, l_out)?;
        let mut launch = self.stream.launch_builder(&self.func_conv1d_fwd);
        launch.arg(x).arg(weight).arg(scale).arg(result);
        for value in &geometry {
            launch.arg(value);
        }
        #[allow(unsafe_code)]
        // SAFETY: exact validated spans and signed kernel geometry; serial deterministic kernel.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch conv1d_forward_portable", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv1d_backward_portable_dev(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        grad_output: &CudaSlice<f32>,
        grad_x: &mut CudaSlice<f32>,
        grad_weight: &mut CudaSlice<f32>,
        grad_scale: &mut CudaSlice<f32>,
        config: &tritium_train::ops::conv1d::Conv1dCfg,
        l_out: usize,
    ) -> Result<(), BackendError> {
        let input_len = config.batch * config.c_in * config.l_in;
        let weight_len = config.c_out * config.c_in_pg() * config.k;
        let output_len = config.batch * config.c_out * l_out;
        if x.len() != input_len
            || weight.len() != weight_len
            || scale.len() != config.c_out
            || grad_output.len() != output_len
            || grad_x.len() != input_len
            || grad_weight.len() != weight_len
            || grad_scale.len() != config.c_out
        {
            return Err(BackendError::ShapeMismatch {
                expected: output_len,
                got: grad_output.len(),
            });
        }
        let k_g = config.c_in_pg() * config.k;
        let n_g = config.n_g();
        let mut columns = self
            .stream
            .alloc_zeros::<f32>(l_out * k_g)
            .map_err(|e| driver_err("allocate Conv1d columns", &e))?;
        let mut group_gradient = self
            .stream
            .alloc_zeros::<f32>(l_out * n_g)
            .map_err(|e| driver_err("allocate Conv1d group gradient", &e))?;
        let mut grad_columns = self
            .stream
            .alloc_zeros::<f32>(l_out * k_g)
            .map_err(|e| driver_err("allocate Conv1d grad columns", &e))?;
        let mut grad_weight_group = self
            .stream
            .alloc_zeros::<f32>(n_g * k_g)
            .map_err(|e| driver_err("allocate Conv1d group weight gradient", &e))?;
        let mut grad_scale_group = self
            .stream
            .alloc_zeros::<f32>(n_g)
            .map_err(|e| driver_err("allocate Conv1d group scale gradient", &e))?;
        let geometry = conv1d_kernel_geometry(config, l_out)?;
        let mut launch = self.stream.launch_builder(&self.func_conv1d_bwd);
        launch
            .arg(x)
            .arg(weight)
            .arg(scale)
            .arg(grad_output)
            .arg(grad_x)
            .arg(grad_weight)
            .arg(grad_scale)
            .arg(&mut columns)
            .arg(&mut group_gradient)
            .arg(&mut grad_columns)
            .arg(&mut grad_weight_group)
            .arg(&mut grad_scale_group);
        for value in &geometry {
            launch.arg(value);
        }
        #[allow(unsafe_code)]
        // SAFETY: exact validated spans and scratch geometry; serial deterministic kernel.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch conv1d_backward_portable", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv2d_forward_portable_dev(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        result: &mut CudaSlice<f32>,
        config: &tritium_train::ops::conv2d::Conv2dCfg,
        height_out: usize,
        width_out: usize,
    ) -> Result<(), BackendError> {
        if x.len() != config.input_elements()
            || weight.len() != config.weight_elements()
            || scale.len() != config.c_out
            || result.len() != config.output_elements()
        {
            return Err(BackendError::ShapeMismatch {
                expected: config.output_elements(),
                got: result.len(),
            });
        }
        let geometry = conv2d_kernel_geometry(config, height_out, width_out)?;
        let mut launch = self.stream.launch_builder(&self.func_conv2d_fwd);
        launch.arg(x).arg(weight).arg(scale).arg(result);
        for value in &geometry {
            launch.arg(value);
        }
        #[allow(unsafe_code)]
        // SAFETY: exact validated spans and signed kernel geometry; serial deterministic kernel.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch conv2d_forward_portable", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv2d_backward_portable_dev(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        grad_output: &CudaSlice<f32>,
        grad_x: &mut CudaSlice<f32>,
        grad_weight: &mut CudaSlice<f32>,
        grad_scale: &mut CudaSlice<f32>,
        config: &tritium_train::ops::conv2d::Conv2dCfg,
        height_out: usize,
        width_out: usize,
    ) -> Result<(), BackendError> {
        if x.len() != config.input_elements()
            || weight.len() != config.weight_elements()
            || scale.len() != config.c_out
            || grad_output.len() != config.output_elements()
            || grad_x.len() != x.len()
            || grad_weight.len() != weight.len()
            || grad_scale.len() != scale.len()
        {
            return Err(BackendError::ShapeMismatch {
                expected: config.output_elements(),
                got: grad_output.len(),
            });
        }
        let patch_rows = height_out * width_out;
        let tile_rows = patch_rows.min(tritium_train::ops::conv2d::CONV2D_PATCH_TILE_ROWS);
        let patch_columns = config.kernel_elements_per_output();
        let group_channels = config.c_out_per_group();
        let mut columns = self
            .stream
            .alloc_zeros::<f32>(tile_rows * patch_columns)
            .map_err(|e| driver_err("allocate Conv2d columns", &e))?;
        let mut group_gradient = self
            .stream
            .alloc_zeros::<f32>(tile_rows * group_channels)
            .map_err(|e| driver_err("allocate Conv2d group gradient", &e))?;
        let mut grad_columns = self
            .stream
            .alloc_zeros::<f32>(tile_rows * patch_columns)
            .map_err(|e| driver_err("allocate Conv2d grad columns", &e))?;
        let mut grad_weight_group = self
            .stream
            .alloc_zeros::<f32>(group_channels * patch_columns)
            .map_err(|e| driver_err("allocate Conv2d group weight gradient", &e))?;
        let mut grad_scale_group = self
            .stream
            .alloc_zeros::<f32>(group_channels)
            .map_err(|e| driver_err("allocate Conv2d group scale gradient", &e))?;
        let geometry = conv2d_kernel_geometry(config, height_out, width_out)?;
        let mut launch = self.stream.launch_builder(&self.func_conv2d_bwd);
        launch
            .arg(x)
            .arg(weight)
            .arg(scale)
            .arg(grad_output)
            .arg(grad_x)
            .arg(grad_weight)
            .arg(grad_scale)
            .arg(&mut columns)
            .arg(&mut group_gradient)
            .arg(&mut grad_columns)
            .arg(&mut grad_weight_group)
            .arg(&mut grad_scale_group);
        for value in &geometry {
            launch.arg(value);
        }
        #[allow(unsafe_code)]
        // SAFETY: exact validated spans and tile scratch geometry; serial deterministic kernel.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch conv2d_backward_portable", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_forward_portable_dev(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        result: &mut CudaSlice<f32>,
        config: &tritium_train::ops::attention::AttentionCfg,
    ) -> Result<(), BackendError> {
        let query_len = config.query_elements().unwrap_or(usize::MAX);
        let kv_len = config.kv_elements().unwrap_or(usize::MAX);
        if !config.buffers_fit(q.len(), k.len(), v.len(), result.len()) {
            return Err(BackendError::ShapeMismatch {
                expected: query_len,
                got: result.len(),
            });
        }
        let mut probabilities = self
            .stream
            .alloc_zeros::<f32>(config.seq * config.seq)
            .map_err(|e| driver_err("allocate attention probabilities", &e))?;
        let geometry = attention_kernel_geometry(config)?;
        let mut launch = self.stream.launch_builder(&self.func_attention_fwd);
        launch
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(result)
            .arg(&mut probabilities);
        for value in &geometry {
            launch.arg(value);
        }
        debug_assert_eq!(k.len(), kv_len);
        #[allow(unsafe_code)]
        // SAFETY: exact spans and positive, bounded geometry; serial deterministic kernel.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch attention_forward_portable", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_backward_portable_dev(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        grad_output: &CudaSlice<f32>,
        grad_q: &mut CudaSlice<f32>,
        grad_k: &mut CudaSlice<f32>,
        grad_v: &mut CudaSlice<f32>,
        config: &tritium_train::ops::attention::AttentionCfg,
    ) -> Result<(), BackendError> {
        if !config.buffers_fit(q.len(), k.len(), v.len(), grad_output.len())
            || grad_q.len() != q.len()
            || grad_k.len() != k.len()
            || grad_v.len() != v.len()
        {
            return Err(BackendError::ShapeMismatch {
                expected: q.len(),
                got: grad_output.len(),
            });
        }
        let scratch_len = config.seq * config.seq;
        let mut probabilities = self
            .stream
            .alloc_zeros::<f32>(scratch_len)
            .map_err(|e| driver_err("allocate attention probabilities", &e))?;
        let mut grad_probabilities = self
            .stream
            .alloc_zeros::<f32>(scratch_len)
            .map_err(|e| driver_err("allocate attention probability gradients", &e))?;
        let geometry = attention_kernel_geometry(config)?;
        let mut launch = self.stream.launch_builder(&self.func_attention_bwd);
        launch
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(grad_output)
            .arg(grad_q)
            .arg(grad_k)
            .arg(grad_v)
            .arg(&mut probabilities)
            .arg(&mut grad_probabilities);
        for value in &geometry {
            launch.arg(value);
        }
        #[allow(unsafe_code)]
        // SAFETY: exact spans and positive, bounded geometry; serial deterministic kernel.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| driver_err("launch attention_backward_portable", &e))?;
        }
        Ok(())
    }

    /// Grouped SALT quantize with an optional per-group Hadamard rotation — the fixed fitter that took
    /// PTQ from 10786× to 1.74× fp. One CUDA block per group; the group is staged in shared memory so
    /// the butterfly and the AbsMean reductions are block-cooperative. `d_rotate` is a per-group 0/1
    /// mask decided once on the host (a group's tail weight is a property of its distribution), or an
    /// empty slice for no rotation. Mirrors `ste::salt_quantize_forward_grouped`.
    ///
    /// # Errors
    /// [`BackendError`] on a bad plane count or group size, a shape overflow, an undersized buffer, or
    /// a launch failure.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // consumed by the parity gate and the DeviceTrainer grouped path
    pub(crate) fn salt_quantize_forward_grouped_dev(
        &self,
        d_master: &CudaSlice<f32>,
        d_quantized: &mut CudaSlice<f32>,
        d_rotate: Option<&CudaSlice<u8>>,
        rows: usize,
        cols: usize,
        planes: usize,
        group: usize,
        iters: usize,
    ) -> Result<(), BackendError> {
        if !(1..=3).contains(&planes) {
            return Err(BackendError::InvalidInput(format!(
                "SALT plane count must be in 1..=3, got {planes}"
            )));
        }
        if group == 0 || group > 256 {
            return Err(BackendError::InvalidInput(format!(
                "SALT group must be in 1..=256 (shared-memory bound), got {group}"
            )));
        }
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("SALT shape overflows usize".into()))?;
        if d_master.len() < len || d_quantized.len() < len {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: d_master.len().min(d_quantized.len()),
            });
        }
        if len == 0 {
            return Ok(());
        }
        let groups = rows * cols.div_ceil(group);
        if let Some(mask) = d_rotate
            && mask.len() < groups
        {
            return Err(BackendError::ShapeMismatch {
                expected: groups,
                got: mask.len(),
            });
        }
        let rows_i = i32::try_from(rows)
            .map_err(|_| BackendError::InvalidInput("SALT rows exceed i32::MAX".into()))?;
        let cols_i = i32::try_from(cols)
            .map_err(|_| BackendError::InvalidInput("SALT cols exceed i32::MAX".into()))?;
        let planes_i = planes as i32;
        let group_i = group as i32;
        let iters_i = i32::try_from(iters)
            .map_err(|_| BackendError::InvalidInput("SALT ITF iters exceed i32::MAX".into()))?;

        // 128 threads: a power of two for the tree reduction, and <= 8 owned elements per thread at
        // the 256 group cap (the kernel's per-thread accumulator bound).
        const THREADS: u32 = 128;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(groups).unwrap_or(u32::MAX), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (256 + THREADS as usize) as u32 * 4,
        };
        // cudarc needs a real slice for the pointer argument. The kernel indexes `rotate_mask[gid]` for
        // every group, so a stand-in must be FULL LENGTH (a 1-byte dummy would read out of bounds);
        // all-zero means "rotate nothing".
        let zeros = match d_rotate {
            Some(_) => None,
            None => Some(
                self.stream
                    .alloc_zeros::<u8>(groups)
                    .map_err(|e| driver_err("alloc rotation mask", &e))?,
            ),
        };
        let mask = d_rotate.or(zeros.as_ref()).expect("one of the two is Some");
        let mut launch = self.stream.launch_builder(&self.func_salt_quantize_grouped);
        launch
            .arg(d_master)
            .arg(d_quantized)
            .arg(mask)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&planes_i)
            .arg(&group_i)
            .arg(&iters_i);
        // SAFETY: one block per group with 128 threads and the declared shared bytes; every buffer
        // length is validated above and the scalars match the kernel ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch salt_quantize_forward_grouped_dev", &e))?;
        }
        Ok(())
    }

    /// Quantize `d_master` into `d_quantized` with the **balanced-ternary ladder**, the device
    /// mirror of [`tritium_train::ops::ste::salt_quantize_forward_grouped_geometric`].
    ///
    /// Differs from [`Self::salt_quantize_forward_grouped_dev`] in three ways that matter here:
    /// planes go up to 9 rather than 3 (the ladder is O(T), so a deep stack is affordable and the
    /// `3^T` enumeration cap does not apply); `grid` replaces `iters` as the fitter's knob; and the
    /// result is reproducible bit-for-bit against the host oracle, because everything after the
    /// single `round` is integer arithmetic.
    ///
    /// # Errors
    /// [`BackendError`] on a plane count outside `1..=9`, a group outside `1..=256`, a buffer
    /// shorter than `rows * cols`, a short rotation mask, or a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn salt_quantize_forward_grouped_geometric_dev(
        &self,
        d_master: &CudaSlice<f32>,
        d_quantized: &mut CudaSlice<f32>,
        d_rotate: Option<&CudaSlice<u8>>,
        rows: usize,
        cols: usize,
        planes: usize,
        group: usize,
        grid: usize,
    ) -> Result<(), BackendError> {
        // 3^9 = 19683 still fits an i32 index and the kernel's `trits[9]`; beyond that the digit
        // extraction would overflow its fixed array.
        if !(1..=9).contains(&planes) {
            return Err(BackendError::InvalidInput(format!(
                "geometric ladder plane count must be in 1..=9, got {planes}"
            )));
        }
        if group == 0 || group > 256 {
            return Err(BackendError::InvalidInput(format!(
                "SALT group must be in 1..=256 (shared-memory bound), got {group}"
            )));
        }
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("SALT shape overflows usize".into()))?;
        if d_master.len() < len || d_quantized.len() < len {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: d_master.len().min(d_quantized.len()),
            });
        }
        if len == 0 {
            return Ok(());
        }
        let groups = rows * cols.div_ceil(group);
        if let Some(mask) = d_rotate
            && mask.len() < groups
        {
            return Err(BackendError::ShapeMismatch {
                expected: groups,
                got: mask.len(),
            });
        }
        let rows_i = i32::try_from(rows)
            .map_err(|_| BackendError::InvalidInput("SALT rows exceed i32::MAX".into()))?;
        let cols_i = i32::try_from(cols)
            .map_err(|_| BackendError::InvalidInput("SALT cols exceed i32::MAX".into()))?;
        let planes_i = planes as i32;
        let group_i = group as i32;
        let grid_i = i32::try_from(grid)
            .map_err(|_| BackendError::InvalidInput("ladder grid exceeds i32::MAX".into()))?;

        const THREADS: u32 = 128;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(groups).unwrap_or(u32::MAX), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (256 + THREADS as usize) as u32 * 4,
        };
        // Same full-length stand-in contract as the ITF path: the kernel indexes `rotate_mask[gid]`
        // for every group, so a 1-byte dummy would read out of bounds.
        let zeros = match d_rotate {
            Some(_) => None,
            None => Some(
                self.stream
                    .alloc_zeros::<u8>(groups)
                    .map_err(|e| driver_err("alloc rotation mask", &e))?,
            ),
        };
        let mask = d_rotate.or(zeros.as_ref()).expect("one of the two is Some");
        let mut launch = self
            .stream
            .launch_builder(&self.func_salt_quantize_grouped_geometric);
        launch
            .arg(d_master)
            .arg(d_quantized)
            .arg(mask)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&planes_i)
            .arg(&group_i)
            .arg(&grid_i);
        // SAFETY: one block per group with 128 threads and the declared shared bytes; every buffer
        // length is validated above and the scalars match the kernel ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch.launch(cfg).map_err(|e| {
                driver_err("launch salt_quantize_forward_grouped_geometric_dev", &e)
            })?;
        }
        Ok(())
    }

    /// Block-wise int8 AdamW (Lever 5): update `d_param` (f32) in place from `d_grad`, with the two
    /// moments held quantized — `d_m_q` signed int8, `d_v_q` unsigned int8 in sqrt-space — plus their
    /// per-block scales. One CUDA block per `INT8_ADAM_BLOCK`-element optimizer block; bit-identical
    /// to the `tritium_train::Int8AdamW` CPU oracle.
    ///
    /// # Errors
    /// [`BackendError`] on a 0 step index, a length mismatch, or a launch failure.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // exercised by the int8-Adam parity gate; wired into DeviceTrainer next
    pub(crate) fn adamw_step_8bit_dev(
        &self,
        d_param: &mut CudaSlice<f32>,
        d_grad: &CudaSlice<f32>,
        d_m_q: &mut CudaSlice<i8>,
        d_v_q: &mut CudaSlice<u8>,
        d_m_scale: &mut CudaSlice<f32>,
        d_v_scale: &mut CudaSlice<f32>,
        step: u64,
        opt: &tritium_train::AdamW,
    ) -> Result<(), BackendError> {
        if step == 0 {
            return Err(BackendError::InvalidInput(
                "AdamW step index is 1-based".into(),
            ));
        }
        let len = d_param.len();
        for got in [d_grad.len(), d_m_q.len(), d_v_q.len()] {
            if got != len {
                return Err(BackendError::ShapeMismatch { expected: len, got });
            }
        }
        let block = tritium_train::INT8_ADAM_BLOCK;
        let nblocks = len.div_ceil(block);
        for got in [d_m_scale.len(), d_v_scale.len()] {
            if got != nblocks {
                return Err(BackendError::ShapeMismatch {
                    expected: nblocks,
                    got,
                });
            }
        }
        if len == 0 {
            return Ok(());
        }
        let len_i = i32::try_from(len)
            .map_err(|_| BackendError::InvalidInput("AdamW length exceeds i32::MAX".into()))?;
        let exp = i32::try_from(step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - opt.beta1.powi(exp);
        let bc2 = 1.0 - opt.beta2.powi(exp);
        let shrink = 1.0 - opt.lr * opt.weight_decay;
        let one_minus_beta1 = 1.0 - opt.beta1;
        let one_minus_beta2 = 1.0 - opt.beta2;

        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(nblocks).unwrap_or(u32::MAX), 1, 1),
            block_dim: (u32::try_from(block).unwrap_or(u32::MAX), 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_adamw_step_8bit);
        launch
            .arg(d_param)
            .arg(d_grad)
            .arg(d_m_q)
            .arg(d_v_q)
            .arg(d_m_scale)
            .arg(d_v_scale)
            .arg(&len_i)
            .arg(&opt.lr)
            .arg(&opt.beta1)
            .arg(&opt.beta2)
            .arg(&one_minus_beta1)
            .arg(&one_minus_beta2)
            .arg(&bc1)
            .arg(&bc2)
            .arg(&opt.eps)
            .arg(&shrink);
        // SAFETY: one block per optimizer block, exactly `block` threads each (matches the kernel's
        // static shared arrays); every buffer length is validated above and the scalars match the ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch adamw_step_8bit_dev", &e))?;
        }
        Ok(())
    }

    /// AdamW on a bf16 master with stochastic rounding (Lever 5). `d_master` is a `u16` bf16 buffer
    /// updated in place; `d_grad`/`d_m`/`d_v` are f32. `seed` is the stochastic-rounding base seed;
    /// the step index is folded in so each step draws a fresh dither. Mirrors `tritium_train::bf16`.
    ///
    /// # Errors
    /// [`BackendError`] on a 0 step index, a length mismatch, or a launch failure.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // exercised by the bf16-master gate; wired into DeviceTrainer next
    pub(crate) fn adamw_step_bf16_master_dev(
        &self,
        d_master: &mut CudaSlice<u16>,
        d_grad: &CudaSlice<f32>,
        d_m: &mut CudaSlice<f32>,
        d_v: &mut CudaSlice<f32>,
        step: u64,
        seed: u64,
        opt: &tritium_train::AdamW,
    ) -> Result<(), BackendError> {
        if step == 0 {
            return Err(BackendError::InvalidInput(
                "AdamW step index is 1-based".into(),
            ));
        }
        let len = d_master.len();
        for got in [d_grad.len(), d_m.len(), d_v.len()] {
            if got != len {
                return Err(BackendError::ShapeMismatch { expected: len, got });
            }
        }
        if len == 0 {
            return Ok(());
        }
        let len_i = i32::try_from(len)
            .map_err(|_| BackendError::InvalidInput("AdamW length exceeds i32::MAX".into()))?;
        let exp = i32::try_from(step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - opt.beta1.powi(exp);
        let bc2 = 1.0 - opt.beta2.powi(exp);
        let shrink = 1.0 - opt.lr * opt.weight_decay;
        let one_minus_beta1 = 1.0 - opt.beta1;
        let one_minus_beta2 = 1.0 - opt.beta2;
        // Fold the step into the dither seed so consecutive steps draw independent rounding noise.
        let dither_seed = seed ^ step;

        let mut launch = self
            .stream
            .launch_builder(&self.func_adamw_step_bf16_master);
        launch
            .arg(d_master)
            .arg(d_grad)
            .arg(d_m)
            .arg(d_v)
            .arg(&len_i)
            .arg(&dither_seed)
            .arg(&opt.lr)
            .arg(&opt.beta1)
            .arg(&opt.beta2)
            .arg(&one_minus_beta1)
            .arg(&one_minus_beta2)
            .arg(&bc1)
            .arg(&bc2)
            .arg(&opt.eps)
            .arg(&shrink);
        // SAFETY: all buffers are length `len`; one thread per element; scalars match the kernel ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(len))
                .map_err(|e| driver_err("launch adamw_step_bf16_master_dev", &e))?;
        }
        Ok(())
    }

    /// Stochastically round an f32 buffer onto the bf16 grid in place (Lever 5 bf16-master validation).
    /// `dither_seed` should already fold in the step index so each round draws fresh noise.
    ///
    /// # Errors
    /// [`BackendError`] on a launch failure.
    #[allow(dead_code)] // consumed by the DeviceTrainer bf16-master validation path
    pub(crate) fn sr_round_to_bf16grid_dev(
        &self,
        buf: &mut CudaSlice<f32>,
        dither_seed: u64,
    ) -> Result<(), BackendError> {
        let len = buf.len();
        if len == 0 {
            return Ok(());
        }
        let len_i = i32::try_from(len).map_err(|_| {
            BackendError::InvalidInput("bf16 grid round length exceeds i32::MAX".into())
        })?;
        let mut launch = self.stream.launch_builder(&self.func_sr_round_to_bf16grid);
        launch.arg(buf).arg(&len_i).arg(&dither_seed);
        // SAFETY: `buf` has `len` elements; one thread per element; scalars match the kernel ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(len))
                .map_err(|e| driver_err("launch sr_round_to_bf16grid_dev", &e))?;
        }
        Ok(())
    }

    /// Apply AdamW to a logical prefix of persistent offload slots. The views
    /// retain the parent buffers' cudarc events, so the default compute stream
    /// waits for the transfer-stream H2D and a later D2H waits for this kernel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adamw_step_dev_prefix(
        &self,
        d_param: &mut CudaSlice<f32>,
        d_grad: &CudaSlice<f32>,
        d_m: &mut CudaSlice<f32>,
        d_v: &mut CudaSlice<f32>,
        len: usize,
        step: u64,
        opt: &tritium_train::AdamW,
    ) -> Result<(), BackendError> {
        if step == 0 {
            return Err(BackendError::InvalidInput(
                "AdamW step index is 1-based".into(),
            ));
        }
        if d_grad.len() != len {
            return Err(BackendError::ShapeMismatch {
                expected: len,
                got: d_grad.len(),
            });
        }
        for got in [d_param.len(), d_m.len(), d_v.len()] {
            if got < len {
                return Err(BackendError::ShapeMismatch { expected: len, got });
            }
        }
        if !self.same_context(d_param)
            || !self.same_context(d_grad)
            || !self.same_context(d_m)
            || !self.same_context(d_v)
        {
            return Err(BackendError::InvalidInput(
                "host-offload AdamW buffers belong to a different CUDA context".into(),
            ));
        }
        if len == 0 {
            return Ok(());
        }
        let len_i = i32::try_from(len)
            .map_err(|_| BackendError::InvalidInput("AdamW length exceeds i32::MAX".into()))?;
        let exp = i32::try_from(step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - opt.beta1.powi(exp);
        let bc2 = 1.0 - opt.beta2.powi(exp);
        let shrink = 1.0 - opt.lr * opt.weight_decay;
        let one_minus_beta1 = 1.0 - opt.beta1;
        let one_minus_beta2 = 1.0 - opt.beta2;
        let mut param = d_param.slice_mut(..len);
        let mut first_moment = d_m.slice_mut(..len);
        let mut second_moment = d_v.slice_mut(..len);

        let mut launch = self.stream.launch_builder(&self.func_adamw_step);
        launch
            .arg(&mut param)
            .arg(d_grad)
            .arg(&mut first_moment)
            .arg(&mut second_moment)
            .arg(&len_i)
            .arg(&opt.lr)
            .arg(&opt.beta1)
            .arg(&opt.beta2)
            .arg(&one_minus_beta1)
            .arg(&one_minus_beta2)
            .arg(&bc1)
            .arg(&bc2)
            .arg(&opt.eps)
            .arg(&shrink);
        // SAFETY: each view covers exactly `len` initialized elements and the
        // gradient has the same length; one thread owns one element.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(len))
                .map_err(|e| driver_err("launch host-offload adamw prefix", &e))?;
        }
        Ok(())
    }

    /// The backend's owned nonblocking CUDA stream. Exposed so the tensor-core training tier in
    /// `crate::train` can build a cuBLASLt handle on the same stream — that module lives
    /// outside `crate::cuda` and cannot reach the `pub(super)` field directly.
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Run synchronous host-side handle construction with this backend's context current.
    ///
    /// Some CUDA libraries (including cudarc's cuBLASLt handle constructor) require a
    /// current context before they create a handle. The guard restores the caller's
    /// prior context even when the operation returns an error or unwinds.
    pub(crate) fn with_current_context<T>(
        &self,
        operation: impl FnOnce() -> T,
    ) -> Result<T, BackendError> {
        let _context = CurrentContextRestore::bind(self.stream.context())?;
        Ok(operation())
    }

    /// `Y[m,n] = s[n]·Σ_k A[m,k]·W[n,k]` on ALREADY-RESIDENT buffers — the device-resident companion
    /// to [`train_forward`](Self::train_forward): same kernel, same `--fmad=false` sequential
    /// reduction, no htod/dtoh. `d_y` must be preallocated `m*n` (e.g. via [`dev_alloc_zeros`]).
    ///
    /// # Errors
    /// [`BackendError`] on launch-bound violation or device failure.
    #[allow(dead_code)]
    pub(crate) fn matmul_forward_dev(
        &self,
        d_a: &CudaSlice<f32>,
        d_w: &CudaSlice<f32>,
        d_s: &CudaSlice<f32>,
        shape: GemmShape,
        d_y: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        Self::check_grad_launch_bounds(m, n, k)?;
        // Guard undersized resident buffers: the kernel indexes inputs unbounded and writes the
        // whole [0, m*n) output, so a too-small buffer is device UB (OOB read / VRAM corruption),
        // not a clean error. `CudaSlice::len()` is a host-side value — free to check. `<` (not `==`)
        // so an oversized `s` (e.g. one shared ones buffer across shapes) is still allowed.
        if d_a.len() < m * k || d_w.len() < n * k || d_s.len() < n || d_y.len() < m * n {
            return Err(BackendError::ShapeMismatch {
                expected: m * n,
                got: d_y.len(),
            });
        }
        if m * n == 0 || k == 0 {
            return Ok(()); // k==0 ⇒ Y = s·0 = 0, and d_y is caller-zeroed.
        }
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let threads = THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (((m * n) as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_train_forward);
        launch
            .arg(d_a)
            .arg(d_w)
            .arg(d_s)
            .arg(d_y)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: same signature/contract as `train_forward`, on resident buffers.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch matmul_forward_dev", &e))?;
        }
        Ok(())
    }

    /// `gA[m,k] = Σ_n gy[m,n]·s[n]·W[n,k]` on resident buffers (device-resident companion to
    /// [`grad_a`](Self::grad_a)). `d_ga` preallocated `m*k`; the kernel writes every element.
    ///
    /// # Errors
    /// [`BackendError`] on launch-bound violation or device failure.
    #[allow(dead_code)]
    pub(crate) fn grad_a_dev(
        &self,
        d_gy: &CudaSlice<f32>,
        d_w: &CudaSlice<f32>,
        d_s: &CudaSlice<f32>,
        shape: GemmShape,
        d_ga: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        Self::check_grad_launch_bounds(m, n, k)?;
        if d_gy.len() < m * n || d_w.len() < n * k || d_s.len() < n || d_ga.len() < m * k {
            return Err(BackendError::ShapeMismatch {
                expected: m * k,
                got: d_ga.len(),
            });
        }
        if m * k == 0 {
            return Ok(());
        }
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let threads = THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (((m * k) as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_grad_a);
        launch
            .arg(d_gy)
            .arg(d_w)
            .arg(d_s)
            .arg(d_ga)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: same signature/contract as `grad_a`, on resident buffers.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch grad_a_dev", &e))?;
        }
        Ok(())
    }

    /// `gW[n,k] = Σ_m gy[m,n]·s[n]·A[m,k]` on resident buffers (device-resident companion to
    /// [`grad_w`](Self::grad_w)). `d_gw` preallocated `n*k`; the kernel writes every element.
    ///
    /// # Errors
    /// [`BackendError`] on launch-bound violation or device failure.
    #[allow(dead_code)]
    pub(crate) fn grad_w_dev(
        &self,
        d_gy: &CudaSlice<f32>,
        d_a: &CudaSlice<f32>,
        d_s: &CudaSlice<f32>,
        shape: GemmShape,
        d_gw: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        Self::check_grad_launch_bounds(m, n, k)?;
        if d_gy.len() < m * n || d_a.len() < m * k || d_s.len() < n || d_gw.len() < n * k {
            return Err(BackendError::ShapeMismatch {
                expected: n * k,
                got: d_gw.len(),
            });
        }
        if n * k == 0 {
            return Ok(());
        }
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let threads = THREADS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (((n * k) as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_grad_w);
        launch
            .arg(d_gy)
            .arg(d_a)
            .arg(d_s)
            .arg(d_gw)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: same signature/contract as `grad_w`, on resident buffers.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch grad_w_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn grad_s_dev(
        &self,
        gy: &CudaSlice<f32>,
        activation: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        shape: GemmShape,
        grad_scale: &mut CudaSlice<f32>,
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        Self::check_grad_launch_bounds(m, n, k)?;
        if gy.len() < m * n
            || activation.len() < m * k
            || weight.len() < n * k
            || grad_scale.len() < n
        {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: grad_scale.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let mut launch = self.stream.launch_builder(&self.func_grad_s);
        launch
            .arg(gy)
            .arg(activation)
            .arg(weight)
            .arg(grad_scale)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        #[allow(unsafe_code)]
        // SAFETY: all resident spans and launch dimensions were validated above.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch grad_s_dev", &e))?;
        }
        Ok(())
    }

    /// Launch config for a 1-thread-per-element elementwise kernel over `n` f32.
    fn elementwise_cfg(n: usize) -> LaunchConfig {
        let threads = THREADS_PER_BLOCK;
        LaunchConfig {
            grid_dim: ((n as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// SiLU forward `y[i] = x[i]·σ(x[i])` on resident buffers (`ops::act::silu_forward`).
    /// `expf` may differ from host libm by ~1 ULP ⇒ gated device==CPU within rel 1e-4.
    ///
    /// # Errors
    /// Device failure via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn silu_forward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if d_x.len() < n || d_y.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: d_y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let mut launch = self.stream.launch_builder(&self.func_silu_fwd);
        launch.arg(d_x).arg(d_y).arg(&ni);
        // SAFETY: signature `(const float* x, float* y, int n)`; one thread per element, `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch silu_forward_dev", &e))?;
        }
        Ok(())
    }

    /// SiLU backward `gx[i] = gy[i]·(s + x·s·(1−s))`, `s=σ(x[i])` (`ops::act::silu_vjp`).
    ///
    /// # Errors
    /// Device failure via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn silu_backward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_gy: &CudaSlice<f32>,
        d_gx: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if d_x.len() < n || d_gy.len() < n || d_gx.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: d_gx.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let mut launch = self.stream.launch_builder(&self.func_silu_bwd);
        launch.arg(d_x).arg(d_gy).arg(d_gx).arg(&ni);
        // SAFETY: signature `(const float* x, const float* gy, float* gx, int n)`; `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch silu_backward_dev", &e))?;
        }
        Ok(())
    }

    /// Elementwise multiply forward `y[i] = a[i]·b[i]` on resident buffers
    /// (`ops::elementwise::mul_forward`; bit-exact).
    ///
    /// # Errors
    /// Device failure via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn ew_mul_forward_dev(
        &self,
        d_a: &CudaSlice<f32>,
        d_b: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if d_a.len() < n || d_b.len() < n || d_y.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: d_y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let mut launch = self.stream.launch_builder(&self.func_ew_mul_fwd);
        launch.arg(d_a).arg(d_b).arg(d_y).arg(&ni);
        // SAFETY: signature `(const float* a, const float* b, float* y, int n)`; `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch ew_mul_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Elementwise multiply backward, one factor: `g_out[i] = gy[i]·other[i]` (`ops::elementwise::mul_vjp`;
    /// bit-exact). Call with `other = b` for `gA`, then `other = a` for `gB`.
    ///
    /// # Errors
    /// Device failure via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn ew_mul_backward_dev(
        &self,
        d_gy: &CudaSlice<f32>,
        d_other: &CudaSlice<f32>,
        d_gout: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if d_gy.len() < n || d_other.len() < n || d_gout.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: d_gout.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let mut launch = self.stream.launch_builder(&self.func_ew_mul_bwd);
        launch.arg(d_gy).arg(d_other).arg(d_gout).arg(&ni);
        // SAFETY: signature `(const float* gy, const float* other, float* g_out, int n)`; `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch ew_mul_backward_dev", &e))?;
        }
        Ok(())
    }

    /// Elementwise add forward `y[i] = a[i]+b[i]` on resident buffers (`ops::elementwise::add_forward`;
    /// bit-exact). Its backward is just [`accumulate_dev`] of `gy` into each input's grad.
    ///
    /// # Errors
    /// Device failure via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn ew_add_forward_dev(
        &self,
        d_a: &CudaSlice<f32>,
        d_b: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if d_a.len() < n || d_b.len() < n || d_y.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: d_y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let mut launch = self.stream.launch_builder(&self.func_ew_add_fwd);
        launch.arg(d_a).arg(d_b).arg(d_y).arg(&ni);
        // SAFETY: signature `(const float* a, const float* b, float* y, int n)`; `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch ew_add_forward_dev", &e))?;
        }
        Ok(())
    }

    /// In-place gradient accumulate `dst[i] += src[i]` on resident buffers — how the device tape sums
    /// a value's grad across its consumers (residuals, tied embedding), matching `grads[id] += v`.
    ///
    /// # Errors
    /// Device failure via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn accumulate_dev(
        &self,
        d_dst: &mut CudaSlice<f32>,
        d_src: &CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if d_dst.len() < n || d_src.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: d_dst.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let mut launch = self.stream.launch_builder(&self.func_accumulate);
        launch.arg(d_dst).arg(d_src).arg(&ni);
        // SAFETY: signature `(float* dst, const float* src, int n)`; in-place read+write, `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch accumulate_dev", &e))?;
        }
        Ok(())
    }

    /// Training RMSNorm forward on resident buffers (`ops::norm::forward`, sequential order —
    /// distinct from the inference tree-order [`rmsnorm`](Self::rmsnorm)). `x`:[rows,cols],
    /// `w`:[cols], `y`:[rows,cols]. One thread per row. Bit-exact vs the CPU op (only +,*,/,sqrt).
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn rmsnorm_forward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_w: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if d_x.len() < rows * cols || d_w.len() < cols || d_y.len() < rows * cols {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_y.len(),
            });
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_rmsnorm_train_fwd);
        launch
            .arg(d_x)
            .arg(d_w)
            .arg(d_y)
            .arg(&ri)
            .arg(&ci)
            .arg(&eps);
        // SAFETY: signature `(const float* x, const float* w, float* y, int rows, int cols, float
        // eps)`; one thread per row, guarded by `r < rows`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch rmsnorm_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Training RMSNorm backward on resident buffers (`ops::norm::vjp`): writes `gx`:[rows,cols] and
    /// `gw`:[cols]. Allocates the per-row `inv[rows]` once (`rmsnorm_train_inv`) and shares it across
    /// `grad_x` (thread/row) and `grad_w` (thread/col). Bit-exact vs the CPU vjp.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)] // resident buffers + shape: a kernel-launch wrapper
    pub(crate) fn rmsnorm_backward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_w: &CudaSlice<f32>,
        d_gy: &CudaSlice<f32>,
        d_gx: &mut CudaSlice<f32>,
        d_gw: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if d_x.len() < rows * cols
            || d_gy.len() < rows * cols
            || d_gx.len() < rows * cols
            || d_w.len() < cols
            || d_gw.len() < cols
        {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_gx.len(),
            });
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut d_inv = self
            .stream
            .alloc_zeros::<f32>(rows)
            .map_err(|e| driver_err("rmsnorm_backward_dev alloc inv", &e))?;
        // inv[r] = 1/sqrt(mean_sq_r + eps) — one thread per row.
        let mut l_inv = self.stream.launch_builder(&self.func_rmsnorm_train_inv);
        l_inv.arg(d_x).arg(&mut d_inv).arg(&ri).arg(&ci).arg(&eps);
        // SAFETY: `(const float* x, float* inv, int rows, int cols, float eps)`; one thread/row.
        #[allow(unsafe_code)]
        unsafe {
            l_inv
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch rmsnorm_train_inv", &e))?;
        }
        // gx[r,·] — one thread per row.
        let mut l_gx = self.stream.launch_builder(&self.func_rmsnorm_train_grad_x);
        l_gx.arg(d_x)
            .arg(d_w)
            .arg(d_gy)
            .arg(&d_inv)
            .arg(d_gx)
            .arg(&ri)
            .arg(&ci);
        // SAFETY: `(const float* x, w, gy, inv, float* gx, int rows, int cols)`; one thread/row.
        #[allow(unsafe_code)]
        unsafe {
            l_gx.launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch rmsnorm_train_grad_x", &e))?;
        }
        // gw[i] = Σ_r … — one thread per column.
        let mut l_gw = self.stream.launch_builder(&self.func_rmsnorm_train_grad_w);
        l_gw.arg(d_x)
            .arg(d_gy)
            .arg(&d_inv)
            .arg(d_gw)
            .arg(&ri)
            .arg(&ci);
        // SAFETY: `(const float* x, gy, inv, float* gw, int rows, int cols)`; one thread/col.
        #[allow(unsafe_code)]
        unsafe {
            l_gw.launch(Self::elementwise_cfg(cols))
                .map_err(|e| driver_err("launch rmsnorm_train_grad_w", &e))?;
        }
        Ok(())
    }

    /// Upload an i32 host slice to a resident device buffer (positions / token ids for rope/gather).
    ///
    /// # Errors
    /// Device failure via the cudarc mapping.
    #[allow(dead_code)]
    pub(crate) fn dev_upload_i32(&self, host: &[i32]) -> Result<CudaSlice<i32>, BackendError> {
        self.stream
            .clone_htod(host)
            .map_err(|e| driver_err("dev_upload_i32 htod", &e))
    }

    /// Upload unsigned portable positions for resident training RoPE.
    pub(crate) fn dev_upload_u32(&self, host: &[u32]) -> Result<CudaSlice<u32>, BackendError> {
        self.stream
            .clone_htod(host)
            .map_err(|e| driver_err("dev_upload_u32 htod", &e))
    }

    /// Multiply a resident buffer by a constant scalar: `y[i] = x[i]·c` (attention's `1/√head_dim`;
    /// bit-exact). Its own vjp shape (backward = `scale_const_dev(gy, c)`).
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn scale_const_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        c: f32,
        n: usize,
    ) -> Result<(), BackendError> {
        if d_x.len() < n || d_y.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: d_y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let mut launch = self.stream.launch_builder(&self.func_scale_const);
        launch.arg(d_x).arg(d_y).arg(&c).arg(&ni);
        // SAFETY: `(const float* x, float* y, float c, int n)`; one thread per element.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch scale_const_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn bias_forward_dev(
        &self,
        x: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("bias geometry overflows usize".into()))?;
        if x.len() < n || bias.len() < cols || y.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_bias_fwd);
        launch.arg(x).arg(bias).arg(y).arg(&ri).arg(&ci);
        #[allow(unsafe_code)]
        // SAFETY: validated buffers cover rows*cols and cols; one thread per output.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch bias_forward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn bias_backward_dev(
        &self,
        gy: &CudaSlice<f32>,
        gb: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("bias geometry overflows usize".into()))?;
        if gy.len() < n || gb.len() < cols {
            return Err(BackendError::ShapeMismatch {
                expected: cols,
                got: gb.len(),
            });
        }
        if cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_bias_bwd);
        launch.arg(gy).arg(gb).arg(&ri).arg(&ci);
        #[allow(unsafe_code)]
        // SAFETY: validated gy and gb spans; one thread per bias column.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(cols))
                .map_err(|e| driver_err("launch bias_backward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn relu2_forward_dev(
        &self,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if x.len() < n || y.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i64;
        let mut launch = self.stream.launch_builder(&self.func_relu2_fwd);
        launch.arg(x).arg(y).arg(&ni);
        #[allow(unsafe_code)]
        // SAFETY: validated x/y spans; one thread per element.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch relu2_forward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn relu2_backward_dev(
        &self,
        x: &CudaSlice<f32>,
        gy: &CudaSlice<f32>,
        gx: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if x.len() < n || gy.len() < n || gx.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: gx.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let ni = n as i64;
        let mut launch = self.stream.launch_builder(&self.func_relu2_bwd);
        launch.arg(x).arg(gy).arg(gx).arg(&ni);
        #[allow(unsafe_code)]
        // SAFETY: validated x/gy/gx spans; one thread per element.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch relu2_backward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn mse_forward_dev(
        &self,
        prediction: &CudaSlice<f32>,
        target: &CudaSlice<f32>,
        loss: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if n == 0 || prediction.len() < n || target.len() < n || loss.is_empty() {
            return Err(BackendError::ShapeMismatch {
                expected: n.max(1),
                got: loss.len(),
            });
        }
        let ni = n as i64;
        let mut launch = self.stream.launch_builder(&self.func_mse_fwd);
        launch.arg(prediction).arg(target).arg(loss).arg(&ni);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; exactly one reduction thread launched.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(1))
                .map_err(|e| driver_err("launch mse_forward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn mse_backward_dev(
        &self,
        prediction: &CudaSlice<f32>,
        target: &CudaSlice<f32>,
        upstream: &CudaSlice<f32>,
        gradient: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), BackendError> {
        if n == 0
            || prediction.len() < n
            || target.len() < n
            || upstream.is_empty()
            || gradient.len() < n
        {
            return Err(BackendError::ShapeMismatch {
                expected: n.max(1),
                got: gradient.len(),
            });
        }
        let ni = n as i64;
        let mut launch = self.stream.launch_builder(&self.func_mse_bwd);
        launch
            .arg(prediction)
            .arg(target)
            .arg(upstream)
            .arg(gradient)
            .arg(&ni);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread per gradient element.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch mse_backward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn softmax_xent_forward_dev(
        &self,
        logits: &CudaSlice<f32>,
        target: &CudaSlice<f32>,
        loss: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("xent geometry overflows usize".into()))?;
        if rows == 0 || cols == 0 || logits.len() < n || target.len() < n || loss.is_empty() {
            return Err(BackendError::ShapeMismatch {
                expected: n.max(1),
                got: loss.len(),
            });
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_softmax_xent_fwd);
        launch.arg(logits).arg(target).arg(loss).arg(&ri).arg(&ci);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; exactly one deterministic reduction thread.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(1))
                .map_err(|e| driver_err("launch softmax_xent_forward_dev", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn topk_kd_forward_dev(
        &self,
        logits: &CudaSlice<f32>,
        indices: &CudaSlice<u32>,
        probabilities: &CudaSlice<f32>,
        loss: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        let dense = rows.checked_mul(cols).ok_or_else(|| {
            BackendError::InvalidInput("top-k KD geometry overflows usize".into())
        })?;
        let sparse = rows.checked_mul(k).ok_or_else(|| {
            BackendError::InvalidInput("top-k KD geometry overflows usize".into())
        })?;
        if rows == 0
            || cols == 0
            || k == 0
            || logits.len() < dense
            || indices.len() < sparse
            || probabilities.len() < sparse
            || loss.is_empty()
        {
            return Err(BackendError::ShapeMismatch {
                expected: dense.max(sparse).max(1),
                got: loss.len(),
            });
        }
        let (rows, cols, k) = (
            i32::try_from(rows)
                .map_err(|_| BackendError::InvalidInput("top-k KD rows exceed i32".into()))?,
            i32::try_from(cols)
                .map_err(|_| BackendError::InvalidInput("top-k KD cols exceed i32".into()))?,
            i32::try_from(k)
                .map_err(|_| BackendError::InvalidInput("top-k KD k exceeds i32".into()))?,
        );
        let mut launch = self.stream.launch_builder(&self.func_topk_kd_fwd);
        launch
            .arg(logits)
            .arg(indices)
            .arg(probabilities)
            .arg(loss)
            .arg(&rows)
            .arg(&cols)
            .arg(&k);
        #[allow(unsafe_code)]
        // SAFETY: validated dense/sparse spans; exactly one deterministic reduction thread.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(1))
                .map_err(|e| driver_err("launch topk_kd_forward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn ste_surrogate_forward_dev(
        &self,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        result: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("STE geometry overflows usize".into()))?;
        if weight.len() < n || scale.len() < rows || result.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: result.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_ste_fwd);
        launch.arg(weight).arg(scale).arg(result).arg(&ri).arg(&ci);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread per weight.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch ste_surrogate_forward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn ste_surrogate_backward_dev(
        &self,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        upstream: &CudaSlice<f32>,
        grad_weight: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("STE geometry overflows usize".into()))?;
        if weight.len() < n || scale.len() < rows || upstream.len() < n || grad_weight.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: grad_weight.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_ste_bwd);
        launch
            .arg(weight)
            .arg(scale)
            .arg(upstream)
            .arg(grad_weight)
            .arg(&ri)
            .arg(&ci);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread per weight gradient.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch ste_surrogate_backward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn lsq_forward_dev(
        &self,
        weight: &CudaSlice<f32>,
        alpha: &CudaSlice<f32>,
        result: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("LSQ geometry overflows usize".into()))?;
        if weight.len() < n || alpha.len() < rows || result.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: result.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_lsq_fwd);
        launch.arg(weight).arg(alpha).arg(result).arg(&ri).arg(&ci);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread per weight.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch lsq_forward_dev", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)] // two inputs, upstream, two outputs, and matrix geometry
    pub(crate) fn lsq_backward_dev(
        &self,
        weight: &CudaSlice<f32>,
        alpha: &CudaSlice<f32>,
        upstream: &CudaSlice<f32>,
        grad_weight: &mut CudaSlice<f32>,
        grad_alpha: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("LSQ geometry overflows usize".into()))?;
        if weight.len() < n
            || alpha.len() < rows
            || upstream.len() < n
            || grad_weight.len() < n
            || grad_alpha.len() < rows
        {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: grad_weight.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut weight_launch = self.stream.launch_builder(&self.func_lsq_bwd_weight);
        weight_launch
            .arg(weight)
            .arg(alpha)
            .arg(upstream)
            .arg(grad_weight)
            .arg(&ri)
            .arg(&ci);
        let mut alpha_launch = self.stream.launch_builder(&self.func_lsq_bwd_alpha);
        alpha_launch
            .arg(weight)
            .arg(alpha)
            .arg(upstream)
            .arg(grad_alpha)
            .arg(&ri)
            .arg(&ci);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; independent one-thread-per-weight and one-thread-per-row kernels.
        unsafe {
            weight_launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch lsq_backward_weight_dev", &e))?;
            alpha_launch
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch lsq_backward_alpha_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn hestia_relax_forward_dev(
        &self,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        tau: &CudaSlice<f32>,
        result: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("HESTIA geometry overflows usize".into()))?;
        if weight.len() < n || scale.len() < rows || tau.is_empty() || result.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: result.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let rows = i32::try_from(rows)
            .map_err(|_| BackendError::InvalidInput("HESTIA rows exceed i32".into()))?;
        let cols = i32::try_from(cols)
            .map_err(|_| BackendError::InvalidInput("HESTIA cols exceed i32".into()))?;
        let mut launch = self.stream.launch_builder(&self.func_hestia_fwd);
        launch
            .arg(weight)
            .arg(scale)
            .arg(tau)
            .arg(result)
            .arg(&rows)
            .arg(&cols);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread writes each output element.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch hestia_relax_forward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn hestia_tau_scratch_bytes(elements: usize) -> Result<u64, BackendError> {
        if elements <= HESTIA_TAU_REDUCTION_CHUNK {
            return Ok(0);
        }
        let partials = elements.div_ceil(HESTIA_TAU_REDUCTION_CHUNK);
        (partials as u64)
            .checked_mul(core::mem::size_of::<f32>() as u64)
            .ok_or_else(|| BackendError::InvalidInput("HESTIA tau scratch overflows u64".into()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hestia_relax_backward_dev(
        &self,
        weight: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        tau: &CudaSlice<f32>,
        upstream: &CudaSlice<f32>,
        grad_weight: &mut CudaSlice<f32>,
        grad_tau: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidInput("HESTIA geometry overflows usize".into()))?;
        if weight.len() < n
            || scale.len() < rows
            || tau.is_empty()
            || upstream.len() < n
            || grad_weight.len() < n
            || grad_tau.is_empty()
        {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: grad_weight.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let rows = i32::try_from(rows)
            .map_err(|_| BackendError::InvalidInput("HESTIA rows exceed i32".into()))?;
        let cols = i32::try_from(cols)
            .map_err(|_| BackendError::InvalidInput("HESTIA cols exceed i32".into()))?;
        let mut weight_launch = self.stream.launch_builder(&self.func_hestia_bwd_weight);
        weight_launch
            .arg(weight)
            .arg(scale)
            .arg(tau)
            .arg(upstream)
            .arg(grad_weight)
            .arg(&rows)
            .arg(&cols);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread writes each weight gradient.
        unsafe {
            weight_launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch hestia_relax_backward_w_dev", &e))?;
        }
        if n <= HESTIA_TAU_REDUCTION_CHUNK {
            let mut tau_launch = self.stream.launch_builder(&self.func_hestia_bwd_tau);
            tau_launch
                .arg(weight)
                .arg(scale)
                .arg(tau)
                .arg(upstream)
                .arg(grad_tau)
                .arg(&rows)
                .arg(&cols);
            #[allow(unsafe_code)]
            // SAFETY: validated spans; exact serial reduction is bounded to one small chunk.
            unsafe {
                tau_launch
                    .launch(Self::elementwise_cfg(1))
                    .map_err(|e| driver_err("launch hestia_relax_backward_tau_dev", &e))?;
            }
        } else {
            let partial_count = n.div_ceil(HESTIA_TAU_REDUCTION_CHUNK);
            let partial_count_i32 = i32::try_from(partial_count).map_err(|_| {
                BackendError::InvalidInput("HESTIA tau partial count exceeds i32".into())
            })?;
            let mut partials = self.dev_alloc_zeros(partial_count)?;
            let mut partial_launch = self
                .stream
                .launch_builder(&self.func_hestia_bwd_tau_partial);
            partial_launch
                .arg(weight)
                .arg(scale)
                .arg(tau)
                .arg(upstream)
                .arg(&mut partials)
                .arg(&rows)
                .arg(&cols);
            let partial_cfg = LaunchConfig {
                grid_dim: (partial_count as u32, 1, 1),
                block_dim: (THREADS_PER_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            #[allow(unsafe_code)]
            // SAFETY: fixed-grid partials own disjoint slots.
            unsafe {
                partial_launch
                    .launch(partial_cfg)
                    .map_err(|e| driver_err("launch hestia_relax_backward_tau_partial", &e))?;
            }
            drop(partial_launch);
            let mut finalize_launch = self
                .stream
                .launch_builder(&self.func_hestia_bwd_tau_finalize);
            finalize_launch
                .arg(&partials)
                .arg(grad_tau)
                .arg(&partial_count_i32);
            let finalize_cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (THREADS_PER_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            #[allow(unsafe_code)]
            // SAFETY: one fixed tree reads every initialized partial and writes one scalar.
            unsafe {
                finalize_launch
                    .launch(finalize_cfg)
                    .map_err(|e| driver_err("launch hestia_relax_backward_tau_finalize", &e))?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fsq_forward_dev(
        &self,
        x: &CudaSlice<f32>,
        levels: &CudaSlice<u32>,
        result: &mut CudaSlice<f32>,
        channels: usize,
        len: usize,
        bound: i32,
        estimator: i32,
        seed: u64,
    ) -> Result<(), BackendError> {
        let n = channels
            .checked_mul(len)
            .ok_or_else(|| BackendError::InvalidInput("FSQ geometry overflows usize".into()))?;
        if x.len() < n || levels.len() < channels || result.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: result.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (channels, len) = (channels as i32, len as i32);
        let mut launch = self.stream.launch_builder(&self.func_fsq_fwd);
        launch
            .arg(x)
            .arg(levels)
            .arg(result)
            .arg(&channels)
            .arg(&len)
            .arg(&bound)
            .arg(&estimator)
            .arg(&seed);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread per FSQ element.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch fsq_forward_dev", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fsq_backward_dev(
        &self,
        x: &CudaSlice<f32>,
        levels: &CudaSlice<u32>,
        upstream: &CudaSlice<f32>,
        grad_x: &mut CudaSlice<f32>,
        channels: usize,
        len: usize,
        bound: i32,
        estimator: i32,
        alpha: f32,
    ) -> Result<(), BackendError> {
        let n = channels
            .checked_mul(len)
            .ok_or_else(|| BackendError::InvalidInput("FSQ geometry overflows usize".into()))?;
        if x.len() < n || levels.len() < channels || upstream.len() < n || grad_x.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: grad_x.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (channels, len) = (channels as i32, len as i32);
        let mut launch = self.stream.launch_builder(&self.func_fsq_bwd);
        launch
            .arg(x)
            .arg(levels)
            .arg(upstream)
            .arg(grad_x)
            .arg(&channels)
            .arg(&len)
            .arg(&bound)
            .arg(&estimator)
            .arg(&alpha);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread per FSQ gradient element.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n))
                .map_err(|e| driver_err("launch fsq_backward_dev", &e))?;
        }
        Ok(())
    }

    pub(crate) fn sgd_step_portable_dev(
        &self,
        parameter: &CudaSlice<f32>,
        gradient: &CudaSlice<f32>,
        updated: &mut CudaSlice<f32>,
        lr: f32,
        n: usize,
    ) -> Result<(), BackendError> {
        if parameter.len() < n || gradient.len() < n || updated.len() < n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: updated.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let n = i64::try_from(n)
            .map_err(|_| BackendError::InvalidInput("SGD length exceeds i64::MAX".into()))?;
        let mut launch = self.stream.launch_builder(&self.func_sgd_step);
        launch
            .arg(parameter)
            .arg(gradient)
            .arg(updated)
            .arg(&lr)
            .arg(&n);
        #[allow(unsafe_code)]
        // SAFETY: validated spans; one thread per parameter element.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(n as usize))
                .map_err(|e| driver_err("launch sgd_step_portable_dev", &e))?;
        }
        Ok(())
    }

    /// Row-softmax forward on resident buffers (`ops::softmax::forward`; expf ⇒ within 1e-4).
    /// `x`,`y`:[rows,cols].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn softmax_forward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        if d_x.len() < rows * cols || d_y.len() < rows * cols {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_y.len(),
            });
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_softmax_fwd);
        launch.arg(d_x).arg(d_y).arg(&ri).arg(&ci);
        // SAFETY: `(const float* x, float* y, int rows, int cols)`; one thread per row.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch softmax_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Softmax backward from the saved probs `p` (`ops::softmax::vjp`). `p`,`gy`,`gx`:[rows,cols].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn softmax_backward_dev(
        &self,
        d_p: &CudaSlice<f32>,
        d_gy: &CudaSlice<f32>,
        d_gx: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        if d_p.len() < rows * cols || d_gy.len() < rows * cols || d_gx.len() < rows * cols {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_gx.len(),
            });
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_softmax_bwd);
        launch.arg(d_p).arg(d_gy).arg(d_gx).arg(&ri).arg(&ci);
        // SAFETY: `(const float* p, const float* gy, float* gx, int rows, int cols)`; thread/row.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch softmax_backward_dev", &e))?;
        }
        Ok(())
    }

    /// Additive causal mask forward on resident scores [rows=queries, cols=keys]
    /// (`ops::softmax::causal_mask_forward`; bit-exact).
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn causal_mask_forward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        if d_x.len() < rows * cols || d_y.len() < rows * cols {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_y.len(),
            });
        }
        if rows * cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_causal_mask_fwd);
        launch.arg(d_x).arg(d_y).arg(&ri).arg(&ci);
        // SAFETY: `(const float* x, float* y, int rows, int cols)`; one thread per element.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows * cols))
                .map_err(|e| driver_err("launch causal_mask_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Causal-mask backward (`ops::softmax::causal_mask_vjp`; bit-exact). `gy`,`gx`:[rows,cols].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn causal_mask_backward_dev(
        &self,
        d_gy: &CudaSlice<f32>,
        d_gx: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        if d_gy.len() < rows * cols || d_gx.len() < rows * cols {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_gx.len(),
            });
        }
        if rows * cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_causal_mask_bwd);
        launch.arg(d_gy).arg(d_gx).arg(&ri).arg(&ci);
        // SAFETY: `(const float* gy, float* gx, int rows, int cols)`; one thread per element.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows * cols))
                .map_err(|e| driver_err("launch causal_mask_backward_dev", &e))?;
        }
        Ok(())
    }

    /// RoPE apply on a resident [n_token, n_head, head_dim] buffer (`ops::rope`; sin/cos ⇒ within
    /// 1e-4). `sign = +1.0` forward, `-1.0` for the vjp (inverse rotation). `positions` is a resident
    /// u32 buffer of length `n_token`.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer / odd head_dim; device failure via cudarc.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)] // resident buffers + rope geometry: a kernel-launch wrapper
    pub(crate) fn rope_apply_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        d_positions: &CudaSlice<u32>,
        n_head: usize,
        head_dim: usize,
        theta: f32,
        n_token: usize,
        sign: f32,
    ) -> Result<(), BackendError> {
        let total = n_token * n_head * head_dim;
        if !head_dim.is_multiple_of(2)
            || d_x.len() < total
            || d_y.len() < total
            || d_positions.len() < n_token
        {
            return Err(BackendError::ShapeMismatch {
                expected: total,
                got: d_y.len(),
            });
        }
        let half = head_dim / 2;
        let pairs = n_token * n_head * half;
        if pairs == 0 {
            return Ok(());
        }
        let (nh, hd, nt) = (n_head as i32, head_dim as i32, n_token as i32);
        let mut launch = self.stream.launch_builder(&self.func_rope_apply);
        launch
            .arg(d_x)
            .arg(d_y)
            .arg(d_positions)
            .arg(&nh)
            .arg(&hd)
            .arg(&theta)
            .arg(&nt)
            .arg(&sign);
        // SAFETY: `(const float* x, float* y, const unsigned int* positions, int n_head, int head_dim,
        // float theta, int n_token, float sign)`; one thread per rotation pair.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(pairs))
                .map_err(|e| driver_err("launch rope_apply_dev", &e))?;
        }
        Ok(())
    }

    /// Extract columns [start, start+len) from a resident [rows,cols] buffer into [rows,len]
    /// (`ops::shape::slice_cols_forward`; bit-exact).
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized/out-of-range buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn slice_cols_forward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        start: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        if start + len > cols || d_x.len() < rows * cols || d_y.len() < rows * len {
            return Err(BackendError::ShapeMismatch {
                expected: rows * len,
                got: d_y.len(),
            });
        }
        if rows * len == 0 {
            return Ok(());
        }
        let (ri, ci, si, li) = (rows as i32, cols as i32, start as i32, len as i32);
        let mut launch = self.stream.launch_builder(&self.func_slice_cols_fwd);
        launch.arg(d_x).arg(d_y).arg(&ri).arg(&ci).arg(&si).arg(&li);
        // SAFETY: `(const float* x, float* y, int rows, int cols, int start, int len)`; thread per
        // output element (rows*len).
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows * len))
                .map_err(|e| driver_err("launch slice_cols_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Insert a resident [rows,len] block into columns [start,start+len) of a [rows,total] buffer
    /// (`dst[r,start+c]=src[r,c]`; bit-exact). Builds `concat_cols` (N inserts) and `slice_cols`'s vjp
    /// (insert into a zeroed buffer).
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized/out-of-range buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn copy_into_cols_dev(
        &self,
        d_src: &CudaSlice<f32>,
        d_dst: &mut CudaSlice<f32>,
        rows: usize,
        total: usize,
        start: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        if start + len > total || d_src.len() < rows * len || d_dst.len() < rows * total {
            return Err(BackendError::ShapeMismatch {
                expected: rows * total,
                got: d_dst.len(),
            });
        }
        if rows * len == 0 {
            return Ok(());
        }
        let (ri, ti, si, li) = (rows as i32, total as i32, start as i32, len as i32);
        let mut launch = self.stream.launch_builder(&self.func_copy_into_cols);
        launch
            .arg(d_src)
            .arg(d_dst)
            .arg(&ri)
            .arg(&ti)
            .arg(&si)
            .arg(&li);
        // SAFETY: `(const float* src, float* dst, int rows, int total, int start, int len)`; thread
        // per source element (rows*len).
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows * len))
                .map_err(|e| driver_err("launch copy_into_cols_dev", &e))?;
        }
        Ok(())
    }

    /// Transpose a resident [rows,cols] buffer → [cols,rows] (`ops::dense::transpose_forward`; also
    /// its own vjp; bit-exact).
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn transpose_forward_dev(
        &self,
        d_x: &CudaSlice<f32>,
        d_y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), BackendError> {
        if d_x.len() < rows * cols || d_y.len() < rows * cols {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_y.len(),
            });
        }
        if rows * cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_transpose_fwd);
        launch.arg(d_x).arg(d_y).arg(&ri).arg(&ci);
        // SAFETY: `(const float* x, float* y, int rows, int cols)`; one thread per element.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows * cols))
                .map_err(|e| driver_err("launch transpose_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Embedding gather forward `y[t,:] = w[tokens[t],:]` on resident buffers
    /// (`ops::embed::gather_forward`; bit-exact). `tokens` is a resident i32 buffer of length `seq`.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn embed_gather_forward_dev(
        &self,
        d_w: &CudaSlice<f32>,
        d_tokens: &CudaSlice<i32>,
        d_y: &mut CudaSlice<f32>,
        seq: usize,
        dim: usize,
    ) -> Result<(), BackendError> {
        if d_tokens.len() < seq || d_y.len() < seq * dim {
            return Err(BackendError::ShapeMismatch {
                expected: seq * dim,
                got: d_y.len(),
            });
        }
        if seq * dim == 0 {
            return Ok(());
        }
        let (si, di) = (seq as i32, dim as i32);
        let mut launch = self.stream.launch_builder(&self.func_embed_gather_fwd);
        launch.arg(d_w).arg(d_tokens).arg(d_y).arg(&si).arg(&di);
        // SAFETY: `(const float* w, const int* tokens, float* y, int seq, int dim)`; thread per
        // output element (seq*dim). w indexed by tokens[t]∈[0,vocab); caller supplies valid ids.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(seq * dim))
                .map_err(|e| driver_err("launch embed_gather_forward_dev", &e))?;
        }
        Ok(())
    }

    /// Embedding gather backward: `gw[v,:] = Σ_{t:tokens[t]==v} gy[t,:]`, summed ascending-t (bit-exact
    /// vs `ops::embed::gather_vjp`; one thread per gw element, no atomics). `gw`:[vocab,dim].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn embed_gather_backward_dev(
        &self,
        d_gy: &CudaSlice<f32>,
        d_tokens: &CudaSlice<i32>,
        d_gw: &mut CudaSlice<f32>,
        seq: usize,
        dim: usize,
        vocab: usize,
    ) -> Result<(), BackendError> {
        if d_gy.len() < seq * dim || d_tokens.len() < seq || d_gw.len() < vocab * dim {
            return Err(BackendError::ShapeMismatch {
                expected: vocab * dim,
                got: d_gw.len(),
            });
        }
        if vocab * dim == 0 {
            return Ok(());
        }
        let (si, di, vi) = (seq as i32, dim as i32, vocab as i32);
        let mut launch = self.stream.launch_builder(&self.func_embed_gather_bwd);
        launch
            .arg(d_gy)
            .arg(d_tokens)
            .arg(d_gw)
            .arg(&si)
            .arg(&di)
            .arg(&vi);
        // SAFETY: `(const float* gy, const int* tokens, float* gw, int seq, int dim, int vocab)`;
        // one thread per gw element (vocab*dim).
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(vocab * dim))
                .map_err(|e| driver_err("launch embed_gather_backward_dev", &e))?;
        }
        Ok(())
    }

    /// Validate, stably group, and upload embedding segment metadata once for
    /// reuse by the tape's backward pass.
    pub(crate) fn prepare_embed_segments(
        &self,
        tokens: &[i32],
        seq: usize,
        vocab: usize,
    ) -> Result<EmbedSegments, BackendError> {
        if tokens.len() != seq {
            return Err(BackendError::ShapeMismatch {
                expected: seq,
                got: tokens.len(),
            });
        }
        let _ = i32::try_from(seq)
            .map_err(|_| BackendError::InvalidInput("embedding seq exceeds i32::MAX".into()))?;
        let vocab_i = i32::try_from(vocab)
            .map_err(|_| BackendError::InvalidInput("embedding vocab exceeds i32::MAX".into()))?;
        for (position, &token) in tokens.iter().enumerate() {
            if token < 0 || token >= vocab_i {
                return Err(BackendError::InvalidInput(format!(
                    "token {token} at position {position} is outside 0..{vocab}"
                )));
            }
        }
        // Stable sort: equal token ids retain ascending original position.
        let mut order: Vec<usize> = (0..seq).collect();
        order.sort_by_key(|&position| tokens[position]);
        let mut rows = Vec::new();
        let mut offsets = vec![0i32];
        let mut positions = Vec::with_capacity(seq);
        for position in order {
            let token = tokens[position];
            if rows.last().copied() != Some(token) {
                if !rows.is_empty() {
                    offsets.push(positions.len() as i32);
                }
                rows.push(token);
            }
            positions.push(position as i32);
        }
        offsets.push(seq as i32);

        let unique_rows = rows.len();
        rows.extend(offsets);
        rows.extend(positions);
        Ok(EmbedSegments {
            unique_rows,
            metadata: self.dev_upload_i32(&rows)?,
            seq,
        })
    }

    /// Deterministic segmented embedding backward using metadata already
    /// uploaded by [`Self::prepare_embed_segments`].
    pub(crate) fn embed_gather_backward_segmented_prepared_dev(
        &self,
        d_gy: &CudaSlice<f32>,
        segments: &EmbedSegments,
        d_gw: &mut CudaSlice<f32>,
        seq: usize,
        dim: usize,
        vocab: usize,
    ) -> Result<(), BackendError> {
        if segments.seq != seq {
            return Err(BackendError::ShapeMismatch {
                expected: segments.seq,
                got: seq,
            });
        }
        let gy_len = seq.checked_mul(dim).ok_or_else(|| {
            BackendError::InvalidInput("embedding gradient shape overflows usize".into())
        })?;
        let gw_len = vocab.checked_mul(dim).ok_or_else(|| {
            BackendError::InvalidInput("embedding weight shape overflows usize".into())
        })?;
        if d_gy.len() < gy_len || d_gw.len() < gw_len {
            return Err(BackendError::ShapeMismatch {
                expected: gw_len,
                got: d_gw.len(),
            });
        }
        let dim_i = i32::try_from(dim)
            .map_err(|_| BackendError::InvalidInput("embedding dim exceeds i32::MAX".into()))?;
        let unique_i = i32::try_from(segments.unique_rows).map_err(|_| {
            BackendError::InvalidInput("unique embedding rows exceed i32::MAX".into())
        })?;
        self.stream
            .memset_zeros(d_gw)
            .map_err(|e| driver_err("zero segmented embedding gradient", &e))?;
        if segments.unique_rows == 0 || dim == 0 || vocab == 0 {
            return Ok(());
        }
        let work = segments.unique_rows.checked_mul(dim).ok_or_else(|| {
            BackendError::InvalidInput("segmented embedding work size overflows usize".into())
        })?;
        let mut launch = self
            .stream
            .launch_builder(&self.func_embed_gather_bwd_segmented);
        launch
            .arg(d_gy)
            .arg(&segments.metadata)
            .arg(d_gw)
            .arg(&unique_i)
            .arg(&dim_i);
        // SAFETY: kernel args match the declaration; metadata was validated
        // and constructed by `prepare_embed_segments`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(work))
                .map_err(|e| driver_err("launch embed_gather_backward_segmented_dev", &e))?;
        }
        Ok(())
    }

    /// Total-cost wrapper used by the correctness/performance gate: host
    /// grouping, metadata upload, zeroing, and segmented kernel.
    #[allow(dead_code)]
    pub(crate) fn embed_gather_backward_segmented_dev(
        &self,
        d_gy: &CudaSlice<f32>,
        tokens: &[i32],
        d_gw: &mut CudaSlice<f32>,
        seq: usize,
        dim: usize,
        vocab: usize,
    ) -> Result<(), BackendError> {
        let segments = self.prepare_embed_segments(tokens, seq, vocab)?;
        self.embed_gather_backward_segmented_prepared_dev(d_gy, &segments, d_gw, seq, dim, vocab)
    }

    /// Softmax cross-entropy backward on resident logits (`ops::loss::softmax_xent_vjp`; expf ⇒ within
    /// 1e-4). `gscale = grad_out/rows`. `logits`,`target`,`g_logits`:[rows,cols].
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on undersized buffer; device failure via cudarc.
    #[allow(dead_code)]
    pub(crate) fn softmax_xent_backward_dev(
        &self,
        d_logits: &CudaSlice<f32>,
        d_target: &CudaSlice<f32>,
        d_glogits: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        gscale: f32,
    ) -> Result<(), BackendError> {
        if d_logits.len() < rows * cols
            || d_target.len() < rows * cols
            || d_glogits.len() < rows * cols
        {
            return Err(BackendError::ShapeMismatch {
                expected: rows * cols,
                got: d_glogits.len(),
            });
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = self.stream.launch_builder(&self.func_softmax_xent_bwd);
        launch
            .arg(d_logits)
            .arg(d_target)
            .arg(d_glogits)
            .arg(&ri)
            .arg(&ci)
            .arg(&gscale);
        // SAFETY: `(const float* logits, const float* target, float* g_logits, int rows, int cols,
        // float gscale)`; one thread per row.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch softmax_xent_backward_dev", &e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn topk_kd_backward_dev(
        &self,
        logits: &CudaSlice<f32>,
        indices: &CudaSlice<u32>,
        probabilities: &CudaSlice<f32>,
        grad_logits: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        k: usize,
        gscale: f32,
    ) -> Result<(), BackendError> {
        let dense = rows.checked_mul(cols).ok_or_else(|| {
            BackendError::InvalidInput("top-k KD geometry overflows usize".into())
        })?;
        let sparse = rows.checked_mul(k).ok_or_else(|| {
            BackendError::InvalidInput("top-k KD geometry overflows usize".into())
        })?;
        if rows == 0
            || cols == 0
            || k == 0
            || logits.len() < dense
            || indices.len() < sparse
            || probabilities.len() < sparse
            || grad_logits.len() < dense
        {
            return Err(BackendError::ShapeMismatch {
                expected: dense.max(sparse),
                got: grad_logits.len(),
            });
        }
        let (rows_i32, cols_i32, k_i32) = (
            i32::try_from(rows)
                .map_err(|_| BackendError::InvalidInput("top-k KD rows exceed i32".into()))?,
            i32::try_from(cols)
                .map_err(|_| BackendError::InvalidInput("top-k KD cols exceed i32".into()))?,
            i32::try_from(k)
                .map_err(|_| BackendError::InvalidInput("top-k KD k exceeds i32".into()))?,
        );
        let mut launch = self.stream.launch_builder(&self.func_topk_kd_bwd);
        launch
            .arg(logits)
            .arg(indices)
            .arg(probabilities)
            .arg(grad_logits)
            .arg(&rows_i32)
            .arg(&cols_i32)
            .arg(&k_i32)
            .arg(&gscale);
        #[allow(unsafe_code)]
        // SAFETY: validated dense/sparse spans; one thread owns each output row.
        unsafe {
            launch
                .launch(Self::elementwise_cfg(rows))
                .map_err(|e| driver_err("launch topk_kd_backward_dev", &e))?;
        }
        Ok(())
    }

    /// Device RMSNorm on host slices (htod → launch → dtoh), **bit-matching**
    /// `tritium_nn::ops::rmsnorm`. A building block for the v0.3.1 device-resident
    /// forward (which calls the same kernel on already-resident buffers, no copies)
    /// and the target of the bit-exact golden.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] if `x`/`w`/`out` lengths disagree; device
    /// failures via the cudarc mapping.
    // Test-exercised (the bit-match golden) until `forward_device` calls it on
    // resident buffers; W1-in-progress.
    #[allow(dead_code)]
    pub(crate) fn rmsnorm(
        &self,
        x: &[f32],
        w: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let n = x.len();
        if w.len() != n || out.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: w.len().min(out.len()),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let d_x = self
            .stream
            .clone_htod(x)
            .map_err(|e| driver_err("rmsnorm htod x", &e))?;
        let d_w = self
            .stream
            .clone_htod(w)
            .map_err(|e| driver_err("rmsnorm htod w", &e))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| driver_err("rmsnorm alloc out", &e))?;

        let n_i = n as i32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_rmsnorm);
        launch
            .arg(&d_x)
            .arg(&d_w)
            .arg(&eps)
            .arg(&n_i)
            .arg(&mut d_out);

        // SAFETY: kernel signature is `(const float* x, const float* w, const float
        // eps, const int n, float* out)`; the args are pushed in that exact order and
        // type. `d_x`/`d_w` are length-`n` device buffers, `d_out` the single length-`n`
        // output, `eps`/`n_i` scalars by value. One block; the kernel bounds its loops
        // by `n`, so no thread reads past any buffer.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch rmsnorm", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_out, out)
            .map_err(|e| driver_err("rmsnorm dtoh", &e))?;
        Ok(())
    }

    /// Device fused RMSNorm + int8 activation-quant (`rmsnorm_quant_f32`) on host
    /// slices. `q_out` receives the int8 values stored as f32 (matching
    /// `act_quant_tiled`); returns the per-tensor activation scale. One block of 256
    /// (a power of two, as the absmax tree reduction requires) with `n*4` dynamic shared
    /// bytes. A standalone regression guard for the fused decode kernel.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on a length mismatch; device errors via cudarc.
    #[allow(dead_code)] // the resident decode path uses its own `f_rmsnorm_quant`; this
    // host-slice wrapper exists for the conformance gate.
    pub(crate) fn rmsnorm_quant(
        &self,
        x: &[f32],
        w: &[f32],
        eps: f32,
        q_out: &mut [f32],
    ) -> Result<f32, BackendError> {
        let n = x.len();
        if w.len() != n || q_out.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: w.len().min(q_out.len()),
            });
        }
        if n == 0 {
            return Ok(0.0);
        }
        let d_x = self
            .stream
            .clone_htod(x)
            .map_err(|e| driver_err("rmsnorm_quant htod x", &e))?;
        let d_w = self
            .stream
            .clone_htod(w)
            .map_err(|e| driver_err("rmsnorm_quant htod w", &e))?;
        let mut d_q = self
            .stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| driver_err("rmsnorm_quant alloc q", &e))?;
        let mut d_scale = self
            .stream
            .alloc_zeros::<f32>(1)
            .map_err(|e| driver_err("rmsnorm_quant alloc scale", &e))?;

        let n_i = n as i32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (n * 4) as u32,
        };
        let mut launch = self.stream.launch_builder(&self.func_rmsnorm_quant);
        launch
            .arg(&d_x)
            .arg(&d_w)
            .arg(&eps)
            .arg(&n_i)
            .arg(&mut d_q)
            .arg(&mut d_scale);

        // SAFETY: kernel signature is `(const float* x, const float* w, const float eps,
        // const int n, float* q_out, float* act_scale)`; args are pushed in that exact
        // order and type. `d_x`/`d_w`/`d_q` are length-`n` device buffers, `d_scale` a
        // single f32, `eps`/`n_i` scalars by value. One block of 256; `n*4` dynamic shared
        // bytes hold `s_x`; the kernel bounds its loops by `n`, so no thread reads past
        // any buffer.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch rmsnorm_quant", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_q, q_out)
            .map_err(|e| driver_err("rmsnorm_quant dtoh q", &e))?;
        let mut scale = [0.0f32; 1];
        self.stream
            .memcpy_dtoh(&d_scale, &mut scale)
            .map_err(|e| driver_err("rmsnorm_quant dtoh scale", &e))?;
        Ok(scale[0])
    }

    /// Device RoPE for one token (M=1 decode) on host slices, **bit-matching**
    /// `tritium_nn::ops::rope_apply`. `cos_t`/`sin_t` are the `head_dim/2` precomputed
    /// f32 trig values for the token's absolute position (built host-side identically
    /// to the host op). In-place on `x` (`[n_head * head_dim]`). A building block for
    /// the device-resident forward.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on a length mismatch; device errors via cudarc.
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(crate) fn rope(
        &self,
        x: &mut [f32],
        cos_t: &[f32],
        sin_t: &[f32],
        n_head: usize,
        head_dim: usize,
    ) -> Result<(), BackendError> {
        let half = head_dim / 2;
        if x.len() != n_head * head_dim || cos_t.len() != half || sin_t.len() != half {
            return Err(BackendError::ShapeMismatch {
                expected: n_head * head_dim,
                got: x.len(),
            });
        }
        let total = n_head * half;
        if total == 0 {
            return Ok(());
        }
        let mut d_x = self
            .stream
            .clone_htod(x)
            .map_err(|e| driver_err("rope htod x", &e))?;
        let d_cos = self
            .stream
            .clone_htod(cos_t)
            .map_err(|e| driver_err("rope htod cos", &e))?;
        let d_sin = self
            .stream
            .clone_htod(sin_t)
            .map_err(|e| driver_err("rope htod sin", &e))?;

        let n_head_i = n_head as i32;
        let head_dim_i = head_dim as i32;
        let threads = 256u32;
        let grid = (total as u32).div_ceil(threads);
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_rope);
        launch
            .arg(&mut d_x)
            .arg(&d_cos)
            .arg(&d_sin)
            .arg(&n_head_i)
            .arg(&head_dim_i);

        // SAFETY: kernel signature `(float* x, const float* cos, const float* sin,
        // int n_head, int head_dim)`; args pushed in that order/type. `d_x` is the
        // length-`n_head*head_dim` in-place buffer, `d_cos`/`d_sin` are length-`half`;
        // the grid covers `n_head*half` threads each guarded by `idx >= total`, and
        // every (head,j) pair is owned by exactly one thread (race-free in-place).
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch rope", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_x, x)
            .map_err(|e| driver_err("rope dtoh", &e))?;
        Ok(())
    }

    /// Device row-wise softmax on host slices, in-place on `x` (`[rows, row_len]`).
    /// Matches `tritium_nn::ops::softmax_rows` except possibly `expf` (device libm vs
    /// host glibc). A building block for the device-resident attention.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on a length mismatch; device errors via cudarc.
    #[allow(dead_code)] // wired into `forward_device` (attention) next; W1-in-progress.
    pub(crate) fn softmax(
        &self,
        x: &mut [f32],
        row_len: usize,
        rows: usize,
    ) -> Result<(), BackendError> {
        if row_len == 0 || x.len() != rows * row_len {
            return Err(BackendError::ShapeMismatch {
                expected: rows * row_len,
                got: x.len(),
            });
        }
        if rows == 0 {
            return Ok(());
        }
        let mut d_x = self
            .stream
            .clone_htod(x)
            .map_err(|e| driver_err("softmax htod", &e))?;
        let row_len_i = row_len as i32;
        let rows_i = rows as i32;
        let threads = 64u32;
        let grid = (rows as u32).div_ceil(threads);
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_softmax);
        launch.arg(&mut d_x).arg(&row_len_i).arg(&rows_i);

        // SAFETY: kernel signature `(float* x, int row_len, int rows)`; args pushed in
        // that order/type. `d_x` is the `[rows*row_len]` in-place buffer; one thread
        // per row, guarded by `row >= rows`, each touching only its own row.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch softmax", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_x, x)
            .map_err(|e| driver_err("softmax dtoh", &e))?;
        Ok(())
    }

    /// Device residual add `x += y` (exact) on host slices. Building block.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(crate) fn residual_add(&self, x: &mut [f32], y: &[f32]) -> Result<(), BackendError> {
        let n = x.len();
        if y.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let mut d_x = self
            .stream
            .clone_htod(x)
            .map_err(|e| driver_err("residual htod x", &e))?;
        let d_y = self
            .stream
            .clone_htod(y)
            .map_err(|e| driver_err("residual htod y", &e))?;
        let n_i = n as i32;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_residual);
        launch.arg(&mut d_x).arg(&d_y).arg(&n_i);
        // SAFETY: signature `(float* x, const float* y, int n)`; pushed in that
        // order; `d_x`/`d_y` are length `n`, one thread per element guarded by `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch residual", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_x, x)
            .map_err(|e| driver_err("residual dtoh", &e))?;
        Ok(())
    }

    /// Device BitNet squared-ReLU FFN gate `gate = relu(gate)² ⊙ up` (in place into
    /// `gate`), bit-matching the host `mlp` gating loop. Building block.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(crate) fn relu2_gate(&self, gate: &mut [f32], up: &[f32]) -> Result<(), BackendError> {
        let n = gate.len();
        if up.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: up.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let mut d_gate = self
            .stream
            .clone_htod(gate)
            .map_err(|e| driver_err("relu2_gate htod gate", &e))?;
        let d_up = self
            .stream
            .clone_htod(up)
            .map_err(|e| driver_err("relu2_gate htod up", &e))?;
        let n_i = n as i32;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_relu2_gate);
        launch.arg(&mut d_gate).arg(&d_up).arg(&n_i);
        // SAFETY: signature `(float* gate, const float* up, int n)`; pushed in that
        // order; both buffers are length `n`, one thread per element guarded by `i < n`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch relu2_gate", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_gate, gate)
            .map_err(|e| driver_err("relu2_gate dtoh", &e))?;
        Ok(())
    }

    /// Device embedding-row gather `out = table[tok]` (exact copy) on host slices.
    /// (Test/building block — uploads `table`; the forward uses the resident table.)
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(crate) fn embedding_gather(
        &self,
        table: &[f32],
        tok: usize,
        n_embd: usize,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        if out.len() != n_embd || table.len() < tok.saturating_add(1) * n_embd {
            return Err(BackendError::ShapeMismatch {
                expected: n_embd,
                got: out.len(),
            });
        }
        if n_embd == 0 {
            return Ok(());
        }
        let d_table = self
            .stream
            .clone_htod(table)
            .map_err(|e| driver_err("embed htod table", &e))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(n_embd)
            .map_err(|e| driver_err("embed alloc out", &e))?;
        let tok_i = tok as i32;
        let n_embd_i = n_embd as i32;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: ((n_embd as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_embed);
        launch
            .arg(&d_table)
            .arg(&tok_i)
            .arg(&n_embd_i)
            .arg(&mut d_out);
        // SAFETY: signature `(const float* table, int tok, int n_embd, float* out)`;
        // pushed in order; `table` covers row `tok`, `out` is length `n_embd`, one
        // thread per element guarded by `i < n_embd`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch embed", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_out, out)
            .map_err(|e| driver_err("embed dtoh", &e))?;
        Ok(())
    }

    /// Device tied LM head `logits[v] = <h, embd[v]>` on host slices, **bit-matching**
    /// the host's sequential dot. (Test/building block — uploads `embd`; the forward
    /// uses the resident embedding table.)
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(crate) fn lm_head(
        &self,
        h: &[f32],
        embd: &[f32],
        n_embd: usize,
        vocab: usize,
        logits: &mut [f32],
    ) -> Result<(), BackendError> {
        if h.len() != n_embd || embd.len() != vocab * n_embd || logits.len() != vocab {
            return Err(BackendError::ShapeMismatch {
                expected: vocab,
                got: logits.len(),
            });
        }
        if vocab == 0 {
            return Ok(());
        }
        let d_h = self
            .stream
            .clone_htod(h)
            .map_err(|e| driver_err("lm_head htod h", &e))?;
        let d_embd = self
            .stream
            .clone_htod(embd)
            .map_err(|e| driver_err("lm_head htod embd", &e))?;
        let mut d_logits = self
            .stream
            .alloc_zeros::<f32>(vocab)
            .map_err(|e| driver_err("lm_head alloc logits", &e))?;
        let n_embd_i = n_embd as i32;
        let vocab_i = vocab as i32;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: ((vocab as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_lm_head);
        launch
            .arg(&d_h)
            .arg(&d_embd)
            .arg(&n_embd_i)
            .arg(&vocab_i)
            .arg(&mut d_logits);
        // SAFETY: signature `(const float* h, const float* embd, int n_embd, int vocab,
        // float* logits)`; pushed in order; `h` length `n_embd`, `embd` length
        // `vocab*n_embd`, `logits` length `vocab`; one thread per vocab row guarded by
        // `v >= vocab`, each reading only its own `embd` row.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch lm_head", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_logits, logits)
            .map_err(|e| driver_err("lm_head dtoh", &e))?;
        Ok(())
    }

    /// Device GQA attention for the M=1 decode token on host slices. Matches
    /// `tritium_nn::ops::gqa_attention` (seq=1) except the inline softmax `expf`
    /// (≤3 ULP). `q` is `[n_head, head_dim]`; `k`/`v` are `[ctx, n_head_kv, head_dim]`;
    /// `limit` is the last visible key index. A building block for `forward_device`.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] on length mismatch; device errors via cudarc.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // wired into `forward_device` next; W1-in-progress.
    pub(crate) fn gqa_attention_decode(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        ctx: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        scale: f32,
        limit: usize,
    ) -> Result<(), BackendError> {
        let q_len = n_head * head_dim;
        let kv_len = ctx * n_head_kv * head_dim;
        if n_head_kv == 0
            || !n_head.is_multiple_of(n_head_kv)
            || q.len() != q_len
            || k.len() != kv_len
            || v.len() != kv_len
            || out.len() != q_len
        {
            return Err(BackendError::ShapeMismatch {
                expected: q_len,
                got: q.len(),
            });
        }
        if n_head == 0 || ctx == 0 {
            return Ok(());
        }
        let d_q = self
            .stream
            .clone_htod(q)
            .map_err(|e| driver_err("attn htod q", &e))?;
        let d_k = self
            .stream
            .clone_htod(k)
            .map_err(|e| driver_err("attn htod k", &e))?;
        let d_v = self
            .stream
            .clone_htod(v)
            .map_err(|e| driver_err("attn htod v", &e))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(q_len)
            .map_err(|e| driver_err("attn alloc out", &e))?;
        let mut d_scores = self
            .stream
            .alloc_zeros::<f32>(n_head * ctx)
            .map_err(|e| driver_err("attn alloc scores", &e))?;

        let ctx_i = ctx as i32;
        let n_head_i = n_head as i32;
        let n_head_kv_i = n_head_kv as i32;
        let head_dim_i = head_dim as i32;
        let limit_i = limit as i32;
        let threads = 64u32;
        let cfg = LaunchConfig {
            grid_dim: ((n_head as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_attn);
        launch
            .arg(&d_q)
            .arg(&d_k)
            .arg(&d_v)
            .arg(&mut d_out)
            .arg(&mut d_scores)
            .arg(&ctx_i)
            .arg(&n_head_i)
            .arg(&n_head_kv_i)
            .arg(&head_dim_i)
            .arg(&scale)
            .arg(&limit_i);

        // SAFETY: kernel signature `(const float* q, const float* k, const float* v,
        // float* out, float* scores, int ctx, int n_head, int n_head_kv, int head_dim,
        // float scale, int limit)`; the 11 args are pushed in that exact order/type.
        // `q`/`out` are length `n_head*head_dim`, `k`/`v` length `ctx*n_head_kv*head_dim`,
        // `scores` length `n_head*ctx`; one thread per head guarded by `h >= n_head`,
        // each touching only its own `q`/`out`/`scores` row and `kv`-selected k/v rows.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch attention", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_out, out)
            .map_err(|e| driver_err("attn dtoh", &e))?;
        Ok(())
    }

    /// Flash-decoding (split-KV) attention over ONE sequence (`n=1`), for the
    /// equivalence gate: contract `q [n_head*head_dim]` against `k`/`v`
    /// `[ctx, n_head_kv, head_dim]` via the `gqa_attention_split_partial_f32` +
    /// `gqa_attention_combine_f32` pair (`n_split` chunks of `chunk` keys), returning
    /// `out [n_head*head_dim]`. Must match [`Self::gqa_attention_decode`] within tol.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_split_dense(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        scale: f32,
        ctx: usize,
        n_split: usize,
        chunk: usize,
    ) -> Result<Vec<f32>, BackendError> {
        // head_dim/32 must fit the kernel's per-lane acc[SPLIT_MAX_HD_PER_LANE=8].
        assert!(
            head_dim <= 256,
            "split-KV attention: head_dim={head_dim} > 256 overflows acc[8] in the partial kernel"
        );
        let q_len = n_head * head_dim;
        let d_q = self
            .stream
            .clone_htod(q)
            .map_err(|e| driver_err("split htod q", &e))?;
        let d_k = self
            .stream
            .clone_htod(k)
            .map_err(|e| driver_err("split htod k", &e))?;
        let d_v = self
            .stream
            .clone_htod(v)
            .map_err(|e| driver_err("split htod v", &e))?;
        let positions = vec![(ctx - 1) as i32];
        let d_pos = self
            .stream
            .clone_htod(&positions)
            .map_err(|e| driver_err("split htod pos", &e))?;
        let mut d_part = self
            .stream
            .alloc_zeros::<f32>(n_head * n_split * (head_dim + 2))
            .map_err(|e| driver_err("split alloc partials", &e))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(q_len)
            .map_err(|e| driver_err("split alloc out", &e))?;

        let (max_ctx_i, nh_i, nhkv_i, hd_i) =
            (ctx as i32, n_head as i32, n_head_kv as i32, head_dim as i32);
        let (n_i, ns_i, chunk_i) = (1i32, n_split as i32, chunk as i32);

        // Partial: one warp (32 threads) per (row, head, split).
        let cfg_p = LaunchConfig {
            grid_dim: ((n_head * n_split) as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lp = self.stream.launch_builder(&self.func_attn_split_partial);
        lp.arg(&d_q)
            .arg(&d_k)
            .arg(&d_v)
            .arg(&mut d_part)
            .arg(&d_pos)
            .arg(&max_ctx_i)
            .arg(&nh_i)
            .arg(&nhkv_i)
            .arg(&hd_i)
            .arg(&scale)
            .arg(&n_i)
            .arg(&ns_i)
            .arg(&chunk_i);
        // SAFETY: matches `gqa_attention_split_partial_f32(q, k, v, partials, positions,
        // max_ctx, n_head, n_head_kv, head_dim, scale, n, n_split, chunk)` — order/types
        // exact; only `partials` mutable. q is n_head*head_dim, k/v are ctx*n_head_kv*head_dim
        // (max_ctx=ctx), partials is n_head*n_split*(head_dim+2); grid covers n_head*n_split
        // warps with the in-kernel `warp >= n*n_head*n_split` guard.
        #[allow(unsafe_code)]
        unsafe {
            lp.launch(cfg_p)
                .map_err(|e| driver_err("launch split partial", &e))?;
        }

        // Combine: one warp per (row, head).
        let cfg_c = LaunchConfig {
            grid_dim: (n_head as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lc = self.stream.launch_builder(&self.func_attn_combine);
        lc.arg(&d_part)
            .arg(&mut d_out)
            .arg(&nh_i)
            .arg(&hd_i)
            .arg(&n_i)
            .arg(&ns_i);
        // SAFETY: matches `gqa_attention_combine_f32(partials, out, n_head, head_dim, n,
        // n_split)`; only `out` mutable; out is n_head*head_dim; grid covers n_head warps.
        #[allow(unsafe_code)]
        unsafe {
            lc.launch(cfg_c)
                .map_err(|e| driver_err("launch split combine", &e))?;
        }

        let mut out = vec![0.0f32; q_len];
        self.stream
            .memcpy_dtoh(&d_out, &mut out)
            .map_err(|e| driver_err("split dtoh out", &e))?;
        Ok(out)
    }

    /// On-device int8 activation quant for the tiled GEMM (one row), on host slices,
    /// **bit-matching** `tritium_nn::ops::quantize_activation_int8`. Writes the
    /// int8-as-f32 values to `q_out` and returns the per-token dequant scale. A
    /// building block for the device-resident decode GEMM.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] if `q_out.len() != act.len()`; device errors.
    #[allow(dead_code)] // wired into the device GEMM next; W1-in-progress.
    pub(crate) fn act_quant_tiled(
        &self,
        act: &[f32],
        q_out: &mut [f32],
    ) -> Result<f32, BackendError> {
        let k = act.len();
        if q_out.len() != k {
            return Err(BackendError::ShapeMismatch {
                expected: k,
                got: q_out.len(),
            });
        }
        if k == 0 {
            return Ok(0.0);
        }
        let d_act = self
            .stream
            .clone_htod(act)
            .map_err(|e| driver_err("act_quant htod", &e))?;
        let mut d_q = self
            .stream
            .alloc_zeros::<f32>(k)
            .map_err(|e| driver_err("act_quant alloc q", &e))?;
        let mut d_scale = self
            .stream
            .alloc_zeros::<f32>(1)
            .map_err(|e| driver_err("act_quant alloc scale", &e))?;
        let k_i = k as i32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_act_quant_tiled);
        launch.arg(&d_act).arg(&k_i).arg(&mut d_q).arg(&mut d_scale);
        // SAFETY: kernel signature `(const float* act, int k, float* q_out, float*
        // act_scale)`; args pushed in that order/type. `act`/`q_out` are length `k`,
        // `act_scale` length 1; a single block, loops bounded by `k`.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch act_quant_tiled", &e))?;
        }
        self.stream
            .memcpy_dtoh(&d_q, q_out)
            .map_err(|e| driver_err("act_quant dtoh q", &e))?;
        let mut scale = [0.0f32; 1];
        self.stream
            .memcpy_dtoh(&d_scale, &mut scale)
            .map_err(|e| driver_err("act_quant dtoh scale", &e))?;
        Ok(scale[0])
    }

    /// Device-resident TQ2_0 mpGEMM for the M=1 decode token (host-slice wrapper):
    /// on-device A8 quant → tiled add-only **f64** GEMM (the reference-matching decode
    /// kernel) → per-token scale fold, chained on device buffers. **Bit-matches** the
    /// host `quantize_activation_int8` + tiled `mpgemm` + fold. `forward_device` keeps
    /// `normed`/`out` resident; this wrapper htod's/dtoh's only for testing.
    ///
    /// # Errors
    /// [`BackendError::InvalidInput`] if `m != 1`, `k` exceeds the tiled cap, or the
    /// buffer is not a TQ2_0 `CudaBuffer`; [`BackendError::ShapeMismatch`] otherwise.
    #[allow(dead_code)] // the resident chain feeds `forward_device` next; W1-in-progress.
    pub(crate) fn mpgemm_device(
        &self,
        normed: &[f32],
        weights: &dyn DeviceBuffer,
        scales: &[f32],
        shape: GemmShape,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        if m != 1 {
            return Err(BackendError::InvalidInput(
                "mpgemm_device is M=1 decode only".into(),
            ));
        }
        let buf = weights
            .as_any()
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| BackendError::InvalidInput("buffer is not a CudaBuffer".into()))?;
        if buf.n != n || buf.k != k {
            return Err(BackendError::ShapeMismatch {
                expected: buf.n * buf.k,
                got: n * k,
            });
        }
        if normed.len() != k || scales.len() != n || out.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: k,
                got: normed.len(),
            });
        }
        if k > TILED_K_MAX {
            return Err(BackendError::InvalidInput(format!(
                "mpgemm_device k={k} exceeds the tiled cap {TILED_K_MAX}"
            )));
        }
        let row_bytes = match buf.stride {
            Stride::Tq2_0 { row_bytes } => row_bytes,
            // Host mpgemm has no TQ1 kernel path (v1: the resident decoder is
            // TQ1's only consumer).
            Stride::Tq1_0 { .. } => {
                return Err(BackendError::UnsupportedFormat(TernaryFormat::Tq1_0));
            }
            Stride::I2sInt8 { .. } => {
                return Err(BackendError::UnsupportedFormat(TernaryFormat::I2sInt8));
            }
        };

        let d_normed = self
            .stream
            .clone_htod(normed)
            .map_err(|e| driver_err("gemm_dev htod normed", &e))?;
        let d_scales = self
            .stream
            .clone_htod(scales)
            .map_err(|e| driver_err("gemm_dev htod scales", &e))?;
        let mut d_q = self
            .stream
            .alloc_zeros::<f32>(k)
            .map_err(|e| driver_err("gemm_dev alloc q", &e))?;
        let mut d_act_scale = self
            .stream
            .alloc_zeros::<f32>(1)
            .map_err(|e| driver_err("gemm_dev alloc scale", &e))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| driver_err("gemm_dev alloc out", &e))?;

        let k_i = k as i32;
        let n_i = n as i32;
        let m_i = 1i32;
        let rb_i = row_bytes as i32;

        // 1. On-device A8 quant: normed -> int8-as-f32 q + per-token act_scale.
        {
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = self.stream.launch_builder(&self.func_act_quant_tiled);
            l.arg(&d_normed)
                .arg(&k_i)
                .arg(&mut d_q)
                .arg(&mut d_act_scale);
            // SAFETY: `act_quant_tiled_f32(const float* act, int k, float* q, float*
            // scale)`; args in order; `d_normed`/`d_q` length `k`, `d_act_scale` 1.
            #[allow(unsafe_code)]
            unsafe {
                l.launch(cfg)
                    .map_err(|e| driver_err("launch gemm_dev quant", &e))?;
            }
        }
        // 2. Tiled add-only f64 GEMM (M=1) with fused act_scale fold.
        //    Epilogue: out[mi,ni] = acc * scales[ni] * act_scale[mi].
        //    Eliminates the separate scale_mul_f32 launch + its memory pass.
        {
            let grid_n = (n as u32).div_ceil(WARPS_PER_BLOCK);
            let cfg = LaunchConfig {
                grid_dim: (grid_n, 1, 1),
                block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
                shared_mem_bytes: (k * 4) as u32,
            };
            let mut l = self.stream.launch_builder(&self.func_tiled_scaled);
            l.arg(&d_q)
                .arg(buf.device.as_ref())
                .arg(&d_scales)
                .arg(&d_act_scale)
                .arg(&mut d_out)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&rb_i);
            // SAFETY: `tq2_0_add_mpgemm_tiled_scaled(act, weights, scales, act_scale,
            // out, m, n, k, row_bytes)`; args in that order.
            #[allow(unsafe_code)]
            unsafe {
                l.launch(cfg)
                    .map_err(|e| driver_err("launch gemm_dev tiled scaled", &e))?;
            }
        }
        self.stream
            .memcpy_dtoh(&d_out, out)
            .map_err(|e| driver_err("gemm_dev dtoh", &e))?;
        Ok(())
    }

    /// Build a fully device-resident decoder ([`CudaDecodeModel`]) from `spec`:
    /// upload the dense fp32 weights + precompute the RoPE table once, share the
    /// already-uploaded ternary weights (`Arc` clone, no re-upload), and allocate the
    /// per-layer KV arenas + the reused scratch. The returned model owns all of this,
    /// so it outlives the borrowed `spec` (the runner can drop its borrow afterwards).
    ///
    /// # Errors
    /// [`BackendError`] if a ternary weight is not a TQ2_0 [`CudaBuffer`], a shape is
    /// inconsistent, or a device allocation/upload fails.
    pub fn build_decode_model(
        &self,
        spec: &DecodeModelSpec,
    ) -> Result<CudaDecodeModel, BackendError> {
        let s = &self.stream;
        let DecodeModelSpec {
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            vocab,
            max_ctx,
            rope_theta,
            rms_eps,
            ..
        } = *spec;
        let q_width = n_head * head_dim;
        let kv_width = n_head_kv * head_dim;
        // ADR 0179 rung 1: f16 KV opt-in. The f16 attention twins are float4-
        // shaped (half4 loads), so the same geometry gate as the split
        // attention applies.
        let kv_dtype = kv_dtype_from_env()?;
        // ADR 0036 L2: opt-in int8 LM-head rung (TRITIUM_LM_HEAD=i8, parsed once,
        // loud-reject on typos). Default f16 stays byte-for-byte the shipped path.
        let head_dtype = lm_head_dtype_from_env()?;
        #[cfg(gemv_pilot)]
        let graph_mode = graph_mode(
            spec,
            kv_dtype,
            head_dtype,
            matches!(s.context().compute_capability(), Ok((8, 9))),
        )?;
        // RFC 0001: kernel numerics tier (TRITIUM_KERNEL_TIER=exact|fast),
        // parsed once at model build — graphs bake the picked symbols at
        // capture, so this is the tier the whole process serves.
        let kernel_tier = kernel_tier_from_env()?;
        // Task #65: node-blocked tree dispatch policy. Default `auto` =
        // per-replay prefix dispatch under the fast tier; 1/0 force/kill
        // (loud-reject on typos; meaningless without the fast tier but
        // harmless — the capture guard requires both).
        let tree_nb = match std::env::var("TRITIUM_TREE_NB") {
            Err(std::env::VarError::NotPresent) => TreeNb::Auto,
            Ok(v) if v == "auto" => TreeNb::Auto,
            Ok(v) if v == "0" => TreeNb::Off,
            Ok(v) if v == "1" => TreeNb::Force,
            Ok(v) => {
                return Err(BackendError::InvalidInput(format!(
                    "TRITIUM_TREE_NB={v:?} — use auto (default), 1 (force) or 0 (off)"
                )));
            }
            Err(e) => {
                return Err(BackendError::InvalidInput(format!("TRITIUM_TREE_NB: {e}")));
            }
        };
        if head_dtype == LmHeadDtype::I8 && !n_embd.is_multiple_of(LM_HEAD_QGROUP) {
            return Err(BackendError::InvalidInput(format!(
                "TRITIUM_LM_HEAD=i8 requires n_embd % {LM_HEAD_QGROUP} == 0 (got {n_embd})"
            )));
        }
        // ADR 0026 Track P: build I2sInt8 IMMA shadows for the prefill
        // tensor-core path (~0.25 B/weight beside the TQ2 rows). Kill switch:
        // TRITIUM_IMMA_PREFILL=0 skips the shadows AND the dispatch; the tune
        // policy `off` ALSO skips the shadows (review N3 — half a GB of
        // shadow that can never dispatch is waste, not caution).
        let imma_tune_policy = match std::env::var("TRITIUM_IMMA_TUNE") {
            Err(std::env::VarError::NotPresent) => ImmaTunePolicy::Tune,
            Ok(v) => match v.as_str() {
                "tune" | "" => ImmaTunePolicy::Tune,
                "load" => ImmaTunePolicy::Load,
                "off" => ImmaTunePolicy::Off,
                other => {
                    return Err(BackendError::InvalidInput(format!(
                        "TRITIUM_IMMA_TUNE={other:?} — use tune, load or off"
                    )));
                }
            },
            Err(e) => {
                return Err(BackendError::InvalidInput(format!(
                    "TRITIUM_IMMA_TUNE: {e}"
                )));
            }
        };
        let enable_imma = match std::env::var("TRITIUM_IMMA_PREFILL") {
            Err(std::env::VarError::NotPresent) => true,
            Ok(v) if v == "0" => false,
            Ok(v) if v == "1" || v.is_empty() => true,
            Ok(v) => {
                return Err(BackendError::InvalidInput(format!(
                    "TRITIUM_IMMA_PREFILL={v:?} — use 1 (default) or 0"
                )));
            }
            Err(e) => {
                return Err(BackendError::InvalidInput(format!(
                    "TRITIUM_IMMA_PREFILL: {e}"
                )));
            }
        } && imma_tune_policy != ImmaTunePolicy::Off;
        // Rust prefill only dispatches dp4a. Avoid allocating unused weight
        // shadows or running NVRTC tuning kernels during model construction.
        #[cfg(gemv_pilot)]
        let enable_imma = enable_imma && graph_mode != "rust";
        if kv_dtype != KvDtype::F32 && !head_dim.is_multiple_of(4) {
            return Err(BackendError::InvalidInput(format!(
                "TRITIUM_KV={kv_dtype:?} requires head_dim % 4 == 0 (got {head_dim})"
            )));
        }
        if kv_dtype.has_scales() && !head_dim.is_multiple_of(KV_QGROUP) {
            return Err(BackendError::InvalidInput(format!(
                "TRITIUM_KV=i8 requires head_dim % {KV_QGROUP} == 0 (got {head_dim})"
            )));
        }
        if kv_dtype.has_scales() && kv_width > 64 * KV_QGROUP {
            // kv_quant_row_q8's shared absmax array holds 64 groups, and the
            // fused-rope twin's dynamic shared (2·kv_width·4 B) must stay
            // under the 48 KiB default the raw handle never opts past.
            return Err(BackendError::InvalidInput(format!(
                "TRITIUM_KV=i8 supports kv_width <= {} (got {kv_width})",
                64 * KV_QGROUP
            )));
        }
        let kv_elem = kv_dtype.elem();
        let half = head_dim / 2;

        // Validate the dense shapes the kernels assume.
        // The i8 dp4a GEMMs read activation rows (`qact + mi*k`) as 4-byte words,
        // so every dimension that can be a batched row stride must be a multiple
        // of 4 — otherwise odd rows misalign and the first prefill/batch decode
        // dies with a cryptic CUDA misaligned-address fault. Reject at build.
        for (dim, name) in [(n_embd, "n_embd"), (q_width, "q_width"), (n_ff, "n_ff")] {
            if dim % 4 != 0 {
                return Err(BackendError::InvalidInput(format!(
                    "decode model {name}={dim} is not a multiple of 4; the int8 \
                     dp4a GEMMs require 4-byte-aligned activation rows"
                )));
            }
        }
        // RoPE (and the fused rope+kv graph kernel) rotates (j, j+half) pairs;
        // an odd head_dim would leave the last arena element unwritten. The CPU
        // op rejects it too — reject here so the CUDA path can't load one.
        if head_dim % 2 != 0 {
            return Err(BackendError::InvalidInput(format!(
                "decode model head_dim={head_dim} must be even (RoPE pairs)"
            )));
        }
        if spec.token_embd.len() != vocab * n_embd {
            return Err(BackendError::ShapeMismatch {
                expected: vocab * n_embd,
                got: spec.token_embd.len(),
            });
        }
        if spec.output_norm.len() != n_embd {
            return Err(BackendError::ShapeMismatch {
                expected: n_embd,
                got: spec.output_norm.len(),
            });
        }

        // RoPE table: cos/sin for every (pos, lane), computed exactly as the host
        // `ops::rope_apply` (f64 inv_freq + sin_cos, cast to f32), so the device
        // rotation bit-matches. `inv_freq[j] = theta^(-2j/head_dim)`.
        let theta = f64::from(rope_theta);
        let inv_head_dim = 1.0f64 / head_dim as f64;
        let inv_freq: Vec<f64> = (0..half)
            .map(|j| theta.powf(-2.0 * j as f64 * inv_head_dim))
            .collect();
        let mut cos_t = vec![0.0f32; max_ctx * half];
        let mut sin_t = vec![0.0f32; max_ctx * half];
        for pos in 0..max_ctx {
            let p = pos as f64;
            for j in 0..half {
                let (sin, cos) = (p * inv_freq[j]).sin_cos();
                cos_t[pos * half + j] = cos as f32;
                sin_t[pos * half + j] = sin as f32;
            }
        }

        let upload = |v: &[f32], what: &str| -> Result<CudaSlice<f32>, BackendError> {
            s.clone_htod(v).map_err(|e| driver_err(what, &e))
        };
        let alloc = |n: usize, what: &str| -> Result<CudaSlice<f32>, BackendError> {
            s.alloc_zeros::<f32>(n).map_err(|e| driver_err(what, &e))
        };

        let d_token_embd = upload(spec.token_embd, "decode token_embd htod")?;
        // f16 copy for the graph LM head. `token_embd` is f16 in the GGUF (widened to f32
        // losslessly on load), so `f16::from_f32` round-trips exactly — the LM head reads
        // identical values from half the bytes.
        let embd_f16: Vec<u16> = spec
            .token_embd
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let d_token_embd_f16 = s
            .clone_htod(&embd_f16)
            .map_err(|e| driver_err("decode token_embd f16 htod", &e))?;
        #[cfg(gemv_pilot)]
        let graph_mode_is_packed = graph_mode == "rust";
        #[cfg(gemv_pilot)]
        let experiments = if n_embd == 2560 && graph_mode_is_packed {
            Experiments::read()?
        } else {
            Experiments::default()
        };
        #[cfg(gemv_pilot)]
        let head_filter = if graph_mode == "rust"
            && n_embd == 2560
            && vocab == 128256
            && std::env::var_os("TRITIUM_FULL_HEAD").is_none()
        {
            let (bytes, scale) = if experiments.head {
                pack_head4(&embd_f16)
            } else {
                pack_head(&embd_f16)
            };
            Some(HeadFilter {
                audit: std::env::var_os("TRITIUM_AUDIT_HEAD").is_some(),
                bytes: s
                    .clone_htod(&bytes)
                    .map_err(|e| driver_err("head bytes", &e))?,
                scale: upload(&scale, "head scales")?,
                estimates: alloc(vocab, "head bounds")?,
            })
        } else {
            None
        };
        // ADR 0036 L2 opt-in: int8 head table + per-64-group absmax/127 f32 scales,
        // built ONLY under TRITIUM_LM_HEAD=i8 (the f16 table above stays resident
        // regardless — embedding gather and the prefill head keep reading it).
        // Quantized host-side from the same f32 (= exactly-f16) values the f16 table
        // holds: q = round(x/scale) half-away-from-zero, clamped to ±127 — the host
        // oracle in tests reproduces this exactly.
        let (d_token_embd_i8, d_lm_head_scales) = if head_dtype == LmHeadDtype::I8 {
            let n_groups = n_embd / LM_HEAD_QGROUP;
            let mut q = vec![0i8; vocab * n_embd];
            let mut sc = vec![0.0f32; vocab * n_groups];
            for v in 0..vocab {
                let row = &spec.token_embd[v * n_embd..(v + 1) * n_embd];
                for g in 0..n_groups {
                    let grp = &row[g * LM_HEAD_QGROUP..(g + 1) * LM_HEAD_QGROUP];
                    let absmax = grp.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                    let scale = absmax / 127.0;
                    sc[v * n_groups + g] = scale;
                    if scale > 0.0 {
                        for (j, &x) in grp.iter().enumerate() {
                            q[v * n_embd + g * LM_HEAD_QGROUP + j] =
                                (x / scale).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
            let d_q = s
                .clone_htod(&q)
                .map_err(|e| driver_err("decode token_embd i8 htod", &e))?;
            let d_sc = s
                .clone_htod(&sc)
                .map_err(|e| driver_err("decode lm_head scales htod", &e))?;
            (Some(d_q), Some(d_sc))
        } else {
            (None, None)
        };
        let d_output_norm = upload(spec.output_norm, "decode output_norm htod")?;
        let d_cos = upload(&cos_t, "decode rope cos htod")?;
        let d_sin = upload(&sin_t, "decode rope sin htod")?;

        // Per-layer weights + KV arenas.
        let mut layers = Vec::with_capacity(spec.layers.len());
        let mut kv_k = Vec::with_capacity(spec.layers.len());
        let mut kv_k_scales = Vec::new();
        let mut kv_v_scales = Vec::new();
        let mut kv_v = Vec::with_capacity(spec.layers.len());
        for ls in &spec.layers {
            let opt_norm = |w: &[f32],
                            width: usize,
                            what: &str|
             -> Result<Option<CudaSlice<f32>>, BackendError> {
                if w.is_empty() {
                    Ok(None)
                } else if w.len() == width {
                    Ok(Some(upload(w, what)?))
                } else {
                    Err(BackendError::ShapeMismatch {
                        expected: width,
                        got: w.len(),
                    })
                }
            };
            if ls.attn_norm.len() != n_embd || ls.ffn_norm.len() != n_embd {
                return Err(BackendError::ShapeMismatch {
                    expected: n_embd,
                    got: ls.attn_norm.len().min(ls.ffn_norm.len()),
                });
            }
            layers.push(ResidentLayer {
                attn_norm: upload(ls.attn_norm, "decode attn_norm htod")?,
                attn_sub_norm: opt_norm(ls.attn_sub_norm, q_width, "decode attn_sub_norm htod")?,
                ffn_norm: upload(ls.ffn_norm, "decode ffn_norm htod")?,
                ffn_sub_norm: opt_norm(ls.ffn_sub_norm, n_ff, "decode ffn_sub_norm htod")?,
                // The seven per-projection linears are what prefill launches
                // — they carry the IMMA shadow (ADR 0026 Track P) unless the
                // kill switch is set.
                q: ResidentLinear::build(s, &ls.q, false, enable_imma)?,
                k: ResidentLinear::build(s, &ls.k, false, enable_imma)?,
                v: ResidentLinear::build(s, &ls.v, false, enable_imma)?,
                o: ResidentLinear::build(s, &ls.o, false, enable_imma)?,
                gate: ResidentLinear::build(s, &ls.gate, false, enable_imma)?,
                up: ResidentLinear::build(s, &ls.up, false, enable_imma)?,
                down: ResidentLinear::build(s, &ls.down, false, enable_imma)?,
                // Only the fused pair launches through the sparse decode-graph
                // slot — bitmaps computed here alone (review N1).
                qkv: ResidentLinear::build_fused(s, &[&ls.q, &ls.k, &ls.v])?,
                gateup: ResidentLinear::build_fused(s, &[&ls.gate, &ls.up])?,
            });
            kv_k.push(
                s.alloc_zeros::<u8>(max_ctx * kv_width * kv_elem)
                    .map_err(|e| driver_err("decode kv_k alloc", &e))?,
            );
            kv_v.push(
                s.alloc_zeros::<u8>(max_ctx * kv_width * kv_elem)
                    .map_err(|e| driver_err("decode kv_v alloc", &e))?,
            );
            if kv_dtype.has_scales() {
                let n_scales = max_ctx * n_head_kv * (head_dim / KV_QGROUP);
                kv_k_scales.push(
                    s.alloc_zeros::<f32>(n_scales)
                        .map_err(|e| driver_err("decode kv_k scales alloc", &e))?,
                );
                kv_v_scales.push(
                    s.alloc_zeros::<f32>(n_scales)
                        .map_err(|e| driver_err("decode kv_v scales alloc", &e))?,
                );
            }
        }

        // Resolve the kernels from the resident modules (decode + the add module's tiled GEMM).
        let f = |m: &Arc<CudaModule>, name: &str| -> Result<CudaFunction, BackendError> {
            m.load_function(name)
                .map_err(|e| driver_err("resolve decode kernel", &e))
        };
        let dm = &self._decode_module;

        // v0.50 opt: warp-parallel attention (1 warp/head, 32 threads) instead of
        // single-thread-per-head. The warp kernel is already loaded by the graph path.
        // It stages `max_ctx` f32 scores in dynamic shared memory; above the 48 KiB
        // default per-launch cap that needs an explicit opt-in, and past the device
        // limit the model is rejected HERE with an actionable error instead of a
        // cryptic launch failure on the first decode step.
        let f_attn = f(dm, KERNEL_NAME_ATTN_WARP)?;
        attn_shared_opt_in(max_ctx, |bytes| {
            f_attn.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        })?;
        // v1.x split attention: the reduce kernel stages the same max_ctx scores in
        // dynamic shared, so it needs the identical opt-in on its own handle.
        let sel = |a, b, c| kv_dtype.pick(a, b, c);
        // ADR 0036 L6 stage 2: the batch/paged/slots families have f32 + f16
        // twins only — the scale rungs keep the f32 names (their batch
        // arenas stay f32 and every f16-twin-reachable entry rejects i8/t2).
        let fh = |a, b| if kv_dtype == KvDtype::F16 { b } else { a };
        let f_attn_scores = f(
            dm,
            sel(
                KERNEL_NAME_ATTN_SCORES,
                KERNEL_NAME_ATTN_SCORES_H,
                KERNEL_NAME_ATTN_SCORES_Q8,
            ),
        )?;
        let f_attn_reduce = f(
            dm,
            sel(
                KERNEL_NAME_ATTN_REDUCE,
                KERNEL_NAME_ATTN_REDUCE_H,
                KERNEL_NAME_ATTN_REDUCE_Q8,
            ),
        )?;
        attn_shared_opt_in(max_ctx, |bytes| {
            f_attn_reduce.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        })?;
        let f_attn_tree_scores = f(
            dm,
            sel(
                KERNEL_NAME_ATTN_TREE_SCORES,
                KERNEL_NAME_ATTN_TREE_SCORES_H,
                KERNEL_NAME_ATTN_TREE_SCORES_Q8,
            ),
        )?;
        let f_attn_tree_reduce = f(
            dm,
            sel(
                KERNEL_NAME_ATTN_TREE_REDUCE,
                KERNEL_NAME_ATTN_TREE_REDUCE_H,
                KERNEL_NAME_ATTN_TREE_REDUCE_Q8,
            ),
        )?;
        attn_shared_opt_in(max_ctx, |bytes| {
            f_attn_tree_reduce.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        })?;
        // I3 paged tree-verify twins (eager paged slot route). The paged
        // reduce stages the same up-to-max_ctx scores in dynamic shared, so
        // it needs the identical opt-in on its own handle.
        let f_kv_append_tree_paged = f(
            dm,
            fh(
                KERNEL_NAME_KV_APPEND_TREE_PAGED,
                KERNEL_NAME_KV_APPEND_TREE_PAGED_H,
            ),
        )?;
        let f_attn_tree_scores_ctrl_paged = f(
            dm,
            fh(
                KERNEL_NAME_ATTN_TREE_SCORES_CTRL_PAGED,
                KERNEL_NAME_ATTN_TREE_SCORES_CTRL_PAGED_H,
            ),
        )?;
        let f_attn_tree_reduce_ctrl_paged = f(
            dm,
            fh(
                KERNEL_NAME_ATTN_TREE_REDUCE_CTRL_PAGED,
                KERNEL_NAME_ATTN_TREE_REDUCE_CTRL_PAGED_H,
            ),
        )?;
        attn_shared_opt_in(max_ctx, |bytes| {
            f_attn_tree_reduce_ctrl_paged.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        })?;
        // I4 batched-slots twins (eager slots route; per-ROW ctrl). Both
        // reduce variants stage up-to-max_ctx scores in dynamic shared —
        // same opt-in as their single-slot siblings.
        let f_kv_append_tree_slots = f(
            dm,
            fh(
                KERNEL_NAME_KV_APPEND_TREE_SLOTS,
                KERNEL_NAME_KV_APPEND_TREE_SLOTS_H,
            ),
        )?;
        let f_attn_tree_scores_slots = f(
            dm,
            fh(
                KERNEL_NAME_ATTN_TREE_SCORES_SLOTS,
                KERNEL_NAME_ATTN_TREE_SCORES_SLOTS_H,
            ),
        )?;
        let f_attn_tree_reduce_slots = f(
            dm,
            fh(
                KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS,
                KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS_H,
            ),
        )?;
        let f_kv_append_tree_slots_paged = f(
            dm,
            fh(
                KERNEL_NAME_KV_APPEND_TREE_SLOTS_PAGED,
                KERNEL_NAME_KV_APPEND_TREE_SLOTS_PAGED_H,
            ),
        )?;
        let f_attn_tree_scores_slots_paged = f(
            dm,
            fh(
                KERNEL_NAME_ATTN_TREE_SCORES_SLOTS_PAGED,
                KERNEL_NAME_ATTN_TREE_SCORES_SLOTS_PAGED_H,
            ),
        )?;
        let f_attn_tree_reduce_slots_paged = f(
            dm,
            fh(
                KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS_PAGED,
                KERNEL_NAME_ATTN_TREE_REDUCE_SLOTS_PAGED_H,
            ),
        )?;
        attn_shared_opt_in(max_ctx, |bytes| {
            f_attn_tree_reduce_slots.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        })?;
        attn_shared_opt_in(max_ctx, |bytes| {
            f_attn_tree_reduce_slots_paged.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        })?;

        // ADR 0026 Track P: dispatch threshold (default 32 = the tuned
        // dp4a/IMMA crossover). Loud-reject selector.
        let imma_min_m = match std::env::var("TRITIUM_IMMA_MIN_M") {
            Err(std::env::VarError::NotPresent) => 32usize,
            Ok(v) => match v.trim().parse::<usize>() {
                Ok(t) if t >= 2 => t,
                _ => {
                    return Err(BackendError::InvalidInput(format!(
                        "TRITIUM_IMMA_MIN_M={v:?} — use an integer >= 2"
                    )));
                }
            },
            Err(e) => {
                return Err(BackendError::InvalidInput(format!(
                    "TRITIUM_IMMA_MIN_M: {e}"
                )));
            }
        };

        // ADR 0026 Track P step 3: resolve the IMMA tile functions at BUILD
        // time for every shadowed (N, K) shape × the prefill M buckets, so
        // the serving path never touches nvrtc or the tune sweep. Policy:
        //   TRITIUM_IMMA_TUNE=tune (default) — sweep on a cold disk cache
        //     (one-time, printed notice; winners persist on disk);
        //   load — disk-cache-or-AOT, never sweeps;
        //   off  — no IMMA functions (dispatch falls back to dp4a).
        let imma_funcs = {
            let policy = if enable_imma {
                imma_tune_policy
            } else {
                ImmaTunePolicy::Off
            };
            let mut map = HashMap::new();
            if policy != ImmaTunePolicy::Off {
                let mut shapes = std::collections::BTreeSet::new();
                for l in &layers {
                    for lin in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                        if lin.imma.is_some() {
                            shapes.insert((lin.n, lin.k));
                        }
                    }
                }
                // Prefill M buckets: 32.. (the dp4a/IMMA crossover) up to
                // 2048+-token one-shot prompts; log2 floor matches
                // ShapeBucket::from_shape, so the disk keys line up.
                for &(n, k) in &shapes {
                    for m_log2 in 5u32..=11 {
                        let shape = GemmShape {
                            m: 1usize << m_log2,
                            n,
                            k,
                        };
                        let tile = match policy {
                            ImmaTunePolicy::Tune => self.resolve_imma_tile(shape),
                            ImmaTunePolicy::Load => crate::autotune::load_cached(
                                &cache_dir(),
                                &self.imma_cache_key(shape),
                            )
                            .unwrap_or(TileConfig::AOT_EQUIVALENT),
                            ImmaTunePolicy::Off => unreachable!(),
                        };
                        // Review N5: a resolution failure for a cached non-AOT tile
                        // degrades to the embedded AOT cubin (correct, slower)
                        // instead of aborting the whole model build. The TILE
                        // must fall back WITH the function — the launch derives
                        // its grid/block geometry from the stored TileConfig,
                        // and the AOT kernel under a big tile's geometry would
                        // compute garbage.
                        let (tile, func) = match self.imma_function_for_tile(tile) {
                            Ok(f) => (tile, f),
                            Err(e) => {
                                eprintln!(
                                    "tritium-cuda: IMMA tile {tile:?} resolution failed ({e}); \
                                     falling back to the AOT tile for ({n},{k},m2^{m_log2})"
                                );
                                (
                                    TileConfig::AOT_EQUIVALENT,
                                    self.imma_function_for_tile(TileConfig::AOT_EQUIVALENT)?,
                                )
                            }
                        };
                        map.insert((n, k, m_log2), (tile, func));
                    }
                }
                if !map.is_empty() {
                    eprintln!(
                        "tritium-cuda: IMMA prefill ready — {} tile functions over {} \
                         weight shapes (TRITIUM_IMMA_TUNE policy applied)",
                        map.len(),
                        shapes.len(),
                    );
                }
            }
            map
        };

        // v2/v3 prefill attention twins for this KV dtype (f32/f16 only; the
        // i8/t2 rungs keep the rev-1 kernel). TRITIUM_ATTN_V2=0 /
        // TRITIUM_ATTN_V3=0 disable — loud reject on anything else (the
        // TRITIUM_IMMA_PREFILL pattern).
        let attn_env = |var: &str| -> Result<bool, BackendError> {
            match std::env::var(var) {
                Err(_) => Ok(true),
                Ok(v) if v == "1" => Ok(true),
                Ok(v) if v == "0" => Ok(false),
                Ok(v) => Err(BackendError::InvalidInput(format!(
                    "{var}={v:?} — use 1 (default) or 0"
                ))),
            }
        };
        let f_attn_batch_v2 = attn_env("TRITIUM_ATTN_V2")?
            .then(|| match kv_dtype {
                KvDtype::F32 => Some(f(dm, KERNEL_NAME_ATTN_BATCH_V2)),
                KvDtype::F16 => Some(f(dm, KERNEL_NAME_ATTN_BATCH_V2_H)),
                KvDtype::I8 | KvDtype::T2 => None,
            })
            .flatten()
            .transpose()?;
        let f_attn_batch_v3 = attn_env("TRITIUM_ATTN_V3")?
            .then(|| match kv_dtype {
                KvDtype::F32 => Some(f(dm, KERNEL_NAME_ATTN_BATCH_V3)),
                KvDtype::F16 => Some(f(dm, KERNEL_NAME_ATTN_BATCH_V3_H)),
                KvDtype::I8 | KvDtype::T2 => None,
            })
            .flatten()
            .transpose()?;

        Ok(CudaDecodeModel {
            stream: Arc::clone(&self.stream),
            f_attn_scores,
            f_attn_reduce,
            tree_scratch: None,
            tree_graphs: None,
            pending_tree: None,
            kv_elem,
            kv_dtype,
            kernel_tier,
            tree_nb,
            kv_k_scales,
            kv_v_scales,
            f_rmsnorm: f(dm, KERNEL_NAME_RMSNORM)?,
            f_rope: f(dm, KERNEL_NAME_ROPE)?,
            f_attn,
            f_residual: f(dm, KERNEL_NAME_RESIDUAL)?,
            f_embed: f(dm, KERNEL_NAME_EMBED)?,
            f_lm_head: f(dm, KERNEL_NAME_LM_HEAD)?,
            f_relu2: f(dm, KERNEL_NAME_RELU2_GATE)?,
            // v1.x: decode-path quants emit PACKED INT8 for the dp4a GEMMs; the
            // f32 quant kernels remain for the public host-facing helpers.
            f_quant: f(dm, KERNEL_NAME_ACT_QUANT_TILED_I8)?,
            f_rmsnorm_quant: f(dm, KERNEL_NAME_RMSNORM_QUANT_I8)?,
            // v0.50 opt: f32-accumulate tiled GEMM (same kernel the graph path uses).
            // f64 is 1/64-rate on the 4090 — the original decode bottleneck. The f32
            // variant stays within the 1e-4 conformance bar (graph path already gated).
            f_tiled: f(&self._module, KERNEL_NAME_TILED_F32)?,
            f_scale: f(dm, KERNEL_NAME_SCALE_MUL)?,
            f_tiled_scaled: f(&self._module, KERNEL_NAME_TILED_I8_SCALED)?,
            f_tq1_tiled_scaled: f(&self._module, KERNEL_NAME_TQ1_TILED_I8_SCALED)?,
            f_tiled_scaled_residual: f(&self._module, KERNEL_NAME_TILED_I8_SCALED_RESIDUAL)?,
            f_rmsnorm_batch: f(dm, KERNEL_NAME_RMSNORM_BATCH)?,
            f_embed_batch: f(dm, KERNEL_NAME_EMBED_BATCH)?,
            f_rope_batch: f(dm, KERNEL_NAME_ROPE_BATCH)?,
            f_quant_batch: f(dm, KERNEL_NAME_ACT_QUANT_BATCH_I8)?,
            f_rmsnorm_quant_batch: f(dm, KERNEL_NAME_RMSNORM_QUANT_BATCH_I8)?,
            f_scale_batch: f(dm, KERNEL_NAME_SCALE_BATCH)?,
            f_kv_append_batch: f(
                dm,
                if kv_dtype == KvDtype::T2 {
                    KERNEL_NAME_KV_APPEND_BATCH_T2
                } else {
                    sel(
                        KERNEL_NAME_KV_APPEND_BATCH,
                        KERNEL_NAME_KV_APPEND_BATCH_H,
                        KERNEL_NAME_KV_APPEND_BATCH_Q8,
                    )
                },
            )?,
            f_attn_batch: f(
                dm,
                sel(
                    KERNEL_NAME_ATTN_BATCH,
                    KERNEL_NAME_ATTN_BATCH_H,
                    KERNEL_NAME_ATTN_BATCH_Q8,
                ),
            )?,
            f_attn_batch_v2,
            f_attn_batch_v3,
            f_attn_tree: f(dm, KERNEL_NAME_ATTN_TREE)?,
            f_attn_tree_scores,
            f_attn_tree_reduce,
            f_kv_append_tree_paged,
            f_attn_tree_scores_ctrl_paged,
            f_attn_tree_reduce_ctrl_paged,
            f_kv_append_tree_slots,
            f_attn_tree_scores_slots,
            f_attn_tree_reduce_slots,
            f_kv_append_tree_slots_paged,
            f_attn_tree_scores_slots_paged,
            f_attn_tree_reduce_slots_paged,
            f_argmax_partial: f(dm, KERNEL_NAME_ARGMAX_PARTIAL)?,
            f_argmax_combine: f(dm, KERNEL_NAME_ARGMAX_COMBINE)?,
            am_scratch: None,
            f_draft_chain_advance: f(dm, KERNEL_NAME_DRAFT_CHAIN_ADVANCE)?,
            chain_scratch: None,
            f_lm_head_tiled: f(dm, KERNEL_NAME_LM_HEAD_TILED_F16)?,
            f_lm_head_f16: f(dm, KERNEL_NAME_LM_HEAD_WARP_F16)?,
            f_lm_head_i8: f(dm, KERNEL_NAME_LM_HEAD_WARP_I8)?,
            f_lm_head_tiled_i8: f(dm, KERNEL_NAME_LM_HEAD_TILED_I8)?,
            head_dtype,
            f_kv_append_mdecode: f(
                dm,
                fh(
                    KERNEL_NAME_KV_APPEND_MDECODE,
                    KERNEL_NAME_KV_APPEND_MDECODE_H,
                ),
            )?,
            f_kv_append_mdecode_paged: f(
                dm,
                fh(
                    KERNEL_NAME_KV_APPEND_MDECODE_PAGED,
                    KERNEL_NAME_KV_APPEND_MDECODE_PAGED_H,
                ),
            )?,
            f_attn_split_partial: f(
                dm,
                fh(
                    KERNEL_NAME_ATTN_SPLIT_PARTIAL,
                    KERNEL_NAME_ATTN_SPLIT_PARTIAL_H,
                ),
            )?,
            f_attn_split_partial_paged: f(
                dm,
                fh(
                    KERNEL_NAME_ATTN_SPLIT_PARTIAL_PAGED,
                    KERNEL_NAME_ATTN_SPLIT_PARTIAL_PAGED_H,
                ),
            )?,
            f_attn_combine: f(dm, KERNEL_NAME_ATTN_COMBINE)?,
            d_token_embd,
            d_token_embd_f16,
            d_token_embd_i8,
            d_lm_head_scales,
            d_output_norm,
            d_cos,
            d_sin,
            layers,
            kv_k,
            kv_v,
            cache_len: 0,
            d_x: alloc(n_embd, "decode d_x")?,
            d_normed: alloc(n_embd, "decode d_normed")?,
            d_q: alloc(q_width, "decode d_q")?,
            d_qkv: alloc(q_width + 2 * kv_width, "decode d_qkv")?,
            d_gateup: alloc(2 * n_ff, "decode d_gateup")?,
            d_knew: alloc(kv_width, "decode d_knew")?,
            d_vnew: alloc(kv_width, "decode d_vnew")?,
            d_attn: alloc(q_width, "decode d_attn")?,
            d_attn_sn: alloc(q_width, "decode d_attn_sn")?,
            d_proj_out: alloc(n_embd, "decode d_proj_out")?,
            d_gate: alloc(n_ff, "decode d_gate")?,
            d_up: alloc(n_ff, "decode d_up")?,
            d_gate_sn: alloc(n_ff, "decode d_gate_sn")?,
            d_scores: alloc(n_head * max_ctx, "decode d_scores")?,
            d_logits: alloc(vocab, "decode d_logits")?,
            // v1.x: packed int8 A8 activations for the dp4a GEMMs (4× smaller than
            // the old int8-as-f32 buffer; the GEMMs read it as 4-byte words).
            d_qact: s
                .alloc_zeros::<i8>(TILED_K_MAX.min(n_ff.max(q_width).max(n_embd)))
                .map_err(|e| driver_err("decode d_qact", &e))?,
            d_act_scale: alloc(1, "decode d_act_scale")?,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            half,
            q_width,
            kv_width,
            n_ff,
            vocab,
            max_ctx,
            rms_eps,
            attn_scale: 1.0f32 / (head_dim as f32).sqrt(),
            d_ctrl: s
                .alloc_zeros::<i32>(CTRL_WORDS)
                .map_err(|e| driver_err("decode d_ctrl", &e))?,
            cap_stream: self
                .stream
                .context()
                .new_stream()
                .map_err(|e| driver_err("decode capture stream", &e))?,
            graph: None,
            #[cfg(gemv_pilot)]
            graph_mode,
            #[cfg(gemv_pilot)]
            greedy_graph: None,
            #[cfg(gemv_pilot)]
            head_filter,
            raw: None,
            #[cfg(gemv_pilot)]
            five_rows: Vec::new(),
            #[cfg(gemv_pilot)]
            experiments,
            #[cfg(gemv_pilot)]
            tiled_keys: Vec::new(),
            #[cfg(gemv_pilot)]
            mirrored: 0,
            #[cfg(gemv_pilot)]
            decode_config: decode_tune::Config::default(),
            #[cfg(gemv_pilot)]
            decode_weights: (n_embd == 2560
                && vocab == 128256
                && graph_mode_is_packed
                && decode_tune::needs_identity())
            .then(|| decode_tune::weights(spec)),
            batch_raw: None,
            imma_funcs,
            imma_min_m,
        })
    }

    /// Pick the add-only kernel for this problem shape. The tiled (decode) kernel
    /// wins for small `M` and is bounded by its shared-memory activation stage
    /// (`K * 4` ≤ 48 KiB); everything else uses the one-thread-per-output kernel.
    fn select_add_kernel(m: usize, k: usize) -> AddKernel {
        if m > 0 && m <= TILED_M_MAX && k <= TILED_K_MAX {
            AddKernel::Tiled
        } else {
            AddKernel::Simple
        }
    }

    /// Run one TQ2_0 add-only mpGEMM through the chosen kernel. Shared by the
    /// public [`TernaryBackend::mpgemm`] (which auto-selects) and the tests (which
    /// force each kernel so both stay gated against the reference).
    ///
    /// # Errors
    /// Validation [`BackendError::ShapeMismatch`] / [`BackendError::UnsupportedFormat`]
    /// as documented on [`TernaryBackend::mpgemm`]; device failures via the cudarc
    /// error mapping.
    #[allow(clippy::too_many_arguments)] // act + weights + scales + shape + format + out + kernel
    pub(super) fn mpgemm_kernel(
        &self,
        act: &[f32],
        weights: &dyn DeviceBuffer,
        scales: &[f32],
        shape: GemmShape,
        format: TernaryFormat,
        out: &mut [f32],
        kernel: AddKernel,
    ) -> Result<(), BackendError> {
        if format != TernaryFormat::Tq2_0 {
            return Err(BackendError::UnsupportedFormat(format));
        }
        let buf = weights
            .as_any()
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| BackendError::InvalidInput("buffer is not a CudaBuffer".into()))?;
        // The add path consumes TQ2_0 rows; an I2sInt8 buffer would mis-address.
        let Stride::Tq2_0 { row_bytes } = buf.stride else {
            return Err(BackendError::UnsupportedFormat(buf.format));
        };

        let GemmShape { m, n, k } = shape;
        // The add kernels use i32 dimensions and a u32 flat-output launch grid.
        // Validate before any shape products or narrowing casts; otherwise an
        // absurd inference request can wrap into a wrong launch/OOB device access.
        Self::check_grad_launch_bounds(m, n, k)?;
        if buf.n != n || buf.k != k {
            return Err(BackendError::ShapeMismatch {
                expected: buf.n * buf.k,
                got: n * k,
            });
        }
        if act.len() != m * k {
            return Err(BackendError::ShapeMismatch {
                expected: m * k,
                got: act.len(),
            });
        }
        if scales.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: scales.len(),
            });
        }
        if out.len() != m * n {
            return Err(BackendError::ShapeMismatch {
                expected: m * n,
                got: out.len(),
            });
        }
        if m == 0 || n == 0 {
            return Ok(());
        }

        let d_act = self
            .stream
            .clone_htod(act)
            .map_err(|e| alloc_or_backend("upload act (htod)", &e, act.len() * 4))?;
        let d_scales = self
            .stream
            .clone_htod(scales)
            .map_err(|e| alloc_or_backend("upload scales (htod)", &e, scales.len() * 4))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|e| alloc_or_backend("alloc out", &e, m * n * 4))?;

        // Kernel-specific launch geometry. Both kernels take the identical argument
        // list, so only the function handle and the grid/shared config differ.
        let (func, cfg) = match kernel {
            AddKernel::Simple => {
                let total = (m * n) as u32;
                let grid = total.div_ceil(THREADS_PER_BLOCK);
                (
                    &self.func,
                    LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (THREADS_PER_BLOCK, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )
            }
            AddKernel::Tiled => {
                // `select_add_kernel` only routes K within the shared budget here;
                // assert it for direct callers (the tests) so an oversized K fails
                // loudly rather than as a cryptic CUDA shared-mem launch error.
                debug_assert!(
                    k <= TILED_K_MAX,
                    "tiled kernel K={k} exceeds the {TILED_K_MAX} shared-mem cap"
                );
                // One warp per output column → a block covers WARPS_PER_BLOCK of N;
                // one block-row per M. Shared memory stages this row's K acts.
                let grid_n = (n as u32).div_ceil(WARPS_PER_BLOCK);
                (
                    &self.func_tiled,
                    LaunchConfig {
                        grid_dim: (grid_n, m as u32, 1),
                        block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
                        shared_mem_bytes: (k * 4) as u32,
                    },
                )
            }
        };

        let m_i = m as i32;
        let n_i = n as i32;
        let k_i = k as i32;
        let row_bytes_i = row_bytes as i32;

        let mut launch = self.stream.launch_builder(func);
        launch
            .arg(&d_act)
            .arg(buf.device.as_ref())
            .arg(&d_scales)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&row_bytes_i);

        // SAFETY: `LaunchArgs::launch` is `unsafe` because the kernel signature is
        // not type-checked against the pushed args. Both `tq2_0_add_mpgemm` and
        // `tq2_0_add_mpgemm_tiled` declare the identical parameter list
        // (`const float*`, `const unsigned char*`, `const float*`, `float*`, then
        // four `int`s), pushed here in that exact order/type. Only `d_out` is
        // mutable (the single `float* out`). Device buffers were sized against
        // `shape` above / in `upload_weights`; the tiled grid covers `M` rows ×
        // `ceil(N / WARPS_PER_BLOCK)` warp-columns with bounds checks (`mi >= m`,
        // `ni >= n`) inside the kernel, and the shared request is `K * 4` bytes,
        // matching the kernel's `extern __shared__ float[K]`. All host scalars
        // outlive the launch.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch tq2_0_add", &e))?;
        }

        self.stream
            .memcpy_dtoh(&d_out, out)
            .map_err(|e| driver_err("download out (dtoh)", &e))?;

        Ok(())
    }

    /// Sparse-aware tiled mpGEMM: same as [`mpgemm_kernel`] with `AddKernel::Tiled`
    /// but passes a pre-computed zero-block bitmap to the sparse kernel variant,
    /// allowing it to skip all-zero 256-trit blocks entirely.
    ///
    /// `bitmap` is the output of [`tritium_format::compute_zero_bitmaps`] — one
    /// u32 per 32 blocks, per row, concatenated in row order. `words_per_row` is
    /// `ceil(num_blocks(k) / 32)`.
    ///
    /// Falls back to the non-sparse tiled kernel if `bitmap` is empty.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // sparse mpgemm host path; test-exercised, not yet in auto-dispatch (1.x)
    pub(super) fn mpgemm_kernel_with_bitmap(
        &self,
        act: &[f32],
        weights: &dyn DeviceBuffer,
        scales: &[f32],
        bitmap: &[u32],
        words_per_row: usize,
        shape: GemmShape,
        format: TernaryFormat,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        if format != TernaryFormat::Tq2_0 {
            return Err(BackendError::UnsupportedFormat(format));
        }
        let buf = weights
            .as_any()
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| BackendError::InvalidInput("buffer is not a CudaBuffer".into()))?;
        let Stride::Tq2_0 { row_bytes } = buf.stride else {
            return Err(BackendError::UnsupportedFormat(buf.format));
        };

        let GemmShape { m, n, k } = shape;
        // Keep sparse inference under the same checked index contract as the
        // dense path. This runs before expected-length products and casts.
        Self::check_grad_launch_bounds(m, n, k)?;
        if buf.n != n || buf.k != k {
            return Err(BackendError::ShapeMismatch {
                expected: buf.n * buf.k,
                got: n * k,
            });
        }
        if act.len() != m * k {
            return Err(BackendError::ShapeMismatch {
                expected: m * k,
                got: act.len(),
            });
        }
        if scales.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: scales.len(),
            });
        }
        if out.len() != m * n {
            return Err(BackendError::ShapeMismatch {
                expected: m * n,
                got: out.len(),
            });
        }
        if m == 0 || n == 0 {
            return Ok(());
        }

        if bitmap.is_empty() {
            return self.mpgemm_kernel(act, weights, scales, shape, format, out, AddKernel::Tiled);
        }

        let d_act = self
            .stream
            .clone_htod(act)
            .map_err(|e| alloc_or_backend("upload act (htod)", &e, act.len() * 4))?;
        let d_scales = self
            .stream
            .clone_htod(scales)
            .map_err(|e| alloc_or_backend("upload scales (htod)", &e, scales.len() * 4))?;
        let d_bitmap = self
            .stream
            .clone_htod(bitmap)
            .map_err(|e| alloc_or_backend("upload bitmap (htod)", &e, bitmap.len() * 4))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|e| alloc_or_backend("alloc out", &e, m * n * 4))?;

        debug_assert!(
            k <= TILED_K_MAX,
            "sparse tiled kernel K={k} exceeds the {TILED_K_MAX} shared-mem cap"
        );
        let grid_n = (n as u32).div_ceil(WARPS_PER_BLOCK);
        let cfg = LaunchConfig {
            grid_dim: (grid_n, m as u32, 1),
            block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
            shared_mem_bytes: (k * 4) as u32,
        };

        let m_i = m as i32;
        let n_i = n as i32;
        let k_i = k as i32;
        let row_bytes_i = row_bytes as i32;
        let wpr_i = words_per_row as i32;

        let mut launch = self.stream.launch_builder(&self.func_tiled_f32_sparse);
        launch
            .arg(&d_act)
            .arg(buf.device.as_ref())
            .arg(&d_scales)
            .arg(&d_bitmap)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&row_bytes_i)
            .arg(&wpr_i);

        // SAFETY: args match the `tq2_0_add_*_sparse` kernel signature `(const float*
        // act, const u8* weights, const float* scales, const u32* bitmap, float* out,
        // int m, int n, int k, int row_bytes, int words_per_row)`, pushed in that exact
        // order/type. `d_act` is `[m,k]`, the weight buffer is the uploaded `[n,k]` TQ2_0
        // rows, `d_scales` is `[n]`, `d_bitmap` is `[n*words_per_row]`, `d_out` is the
        // `[m,n]` output. The grid is `(grid_n, m)`, `k*4` dynamic shared bytes; the
        // kernel bounds every loop by the int dims, so no thread reads past a buffer.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch tq2_0_add_sparse", &e))?;
        }

        self.stream
            .memcpy_dtoh(&d_out, out)
            .map_err(|e| driver_err("download out (dtoh)", &e))?;

        Ok(())
    }

    /// Upload one validated rank-2 SALT V2 tensor without materializing dense weights.
    ///
    /// The selected codec is applied independently to every present tile plane.
    /// Device memory retains exact encoded payload and tensor-declared f16 scales,
    /// complete two-bit allocation-map bytes, and one coarse u32 plane-rank
    /// prefix per 256-tile block after the first. Terminal map bits ride in the
    /// mandatory launch scalar. Missing planes consume no payload or scale bytes.
    ///
    /// # Errors
    /// Rejects non-matrices, dimensions or offsets that exceed the kernel's u32
    /// ABI, codec-incompatible S34 groups, accounting overflow, and driver
    /// allocation/upload failures.
    pub fn upload_salt_v2(
        &self,
        tensor: &SaltV2Tensor,
        codec: SaltV2Codec,
    ) -> Result<SaltV2ResidentTensor, BackendError> {
        if !matches!(tensor.transform(), SaltV2Transform::None) {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 CUDA does not implement tensor transform {:?}; only None is accepted",
                tensor.transform()
            )));
        }
        if tensor.dims().len() != 2 {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 CUDA requires rank 2, got rank {}",
                tensor.dims().len()
            )));
        }
        let rows = usize::try_from(tensor.dims()[0]).map_err(|_| {
            BackendError::InvalidInput(format!(
                "SALT V2 row dimension {} exceeds host usize",
                tensor.dims()[0]
            ))
        })?;
        let columns = usize::try_from(tensor.dims()[1]).map_err(|_| {
            BackendError::InvalidInput(format!(
                "SALT V2 column dimension {} exceeds host usize",
                tensor.dims()[1]
            ))
        })?;
        let coefficients = rows.checked_mul(columns).ok_or_else(|| {
            BackendError::InvalidInput("SALT V2 matrix dimension product overflows usize".into())
        })?;
        if coefficients != tensor.logical_coefficients() {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 shape has {coefficients} coefficients but tensor has {}",
                tensor.logical_coefficients()
            )));
        }
        let codec_tag = match codec {
            SaltV2Codec::D2 => 0,
            SaltV2Codec::B3 => 1,
            SaltV2Codec::S34 => 2,
            _ => {
                return Err(BackendError::InvalidInput(format!(
                    "unsupported SALT V2 CUDA codec {codec:?}"
                )));
            }
        };
        let to_u32 = |value: usize, field: &str| {
            u32::try_from(value).map_err(|_| {
                BackendError::InvalidInput(format!("SALT V2 {field} exceeds the u32 kernel ABI"))
            })
        };
        to_u32(rows, "row count")?;
        to_u32(columns, "column count")?;
        to_u32(tensor.tiles().len(), "tile count")?;
        let scale_group_size = to_u32(tensor.scale_group_size(), "scale-group size")?;

        let plane_count = tensor.tiles().iter().try_fold(0usize, |total, tile| {
            total.checked_add(tile.planes().len()).ok_or_else(|| {
                BackendError::InvalidInput("SALT V2 present plane count overflows usize".into())
            })
        })?;
        to_u32(plane_count, "present plane count")?;
        let planned = SaltV2IndexedRuntimeLedger::for_tensor(tensor, codec).map_err(|error| {
            BackendError::InvalidInput(format!("SALT V2 indexed-runtime planning failed: {error}"))
        })?;

        let mut payload = Vec::<u8>::new();
        let mut scale_bits = Vec::<u16>::new();
        let map_bytes = usize::try_from(planned.allocation_map_bytes()).map_err(|_| {
            BackendError::InvalidInput("SALT V2 map bytes exceed host usize".into())
        })?;
        let rank_prefix_bytes = usize::try_from(planned.rank_prefix_bytes()).map_err(|_| {
            BackendError::InvalidInput("SALT V2 rank-prefix bytes exceed host usize".into())
        })?;
        let index_bytes = map_bytes.checked_add(rank_prefix_bytes).ok_or_else(|| {
            BackendError::InvalidInput("SALT V2 index bytes overflow usize".into())
        })?;
        let mut allocation_map = Vec::<u8>::new();
        allocation_map
            .try_reserve_exact(map_bytes)
            .map_err(|_| BackendError::OutOfMemory {
                requested: map_bytes,
            })?;
        allocation_map.resize(map_bytes, 0);
        let mut rank_prefixes = Vec::<u32>::new();
        rank_prefixes
            .try_reserve_exact(rank_prefix_bytes / core::mem::size_of::<u32>())
            .map_err(|_| BackendError::OutOfMemory {
                requested: rank_prefix_bytes,
            })?;
        let mut terminal_map_value = 0_u32;
        let mut planes_before_tile = 0usize;

        for (tile_index, tile) in tensor.tiles().iter().enumerate() {
            if tile_index != 0
                && tile_index.is_multiple_of(
                    tritium_format::salt_v2_package::SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES,
                )
            {
                rank_prefixes.push(to_u32(planes_before_tile, "rank prefix")?);
            }
            let map_code = u8::try_from(tile.planes().len() - 1)
                .map_err(|_| BackendError::InvalidInput("SALT V2 plane count underflow".into()))?;
            let map_bit = tile_index.checked_mul(2).ok_or_else(|| {
                BackendError::InvalidInput("SALT V2 map bit offset overflows usize".into())
            })?;
            if map_bit < map_bytes * 8 {
                allocation_map[map_bit / 8] |= map_code << (map_bit % 8);
            } else {
                terminal_map_value |= u32::from(map_code) << (map_bit - map_bytes * 8);
            }
            for plane in tile.planes() {
                let packed = pack_salt_v2_cuda_plane(codec, plane.trits())?;
                payload.extend_from_slice(&packed);
                scale_bits.extend(plane.scales().iter().map(|scale| scale.to_bits()));
            }
            planes_before_tile = planes_before_tile
                .checked_add(tile.planes().len())
                .ok_or_else(|| {
                    BackendError::InvalidInput("SALT V2 plane rank overflows usize".into())
                })?;
        }
        debug_assert_eq!(planes_before_tile, plane_count);
        to_u32(payload.len(), "payload byte count")?;
        to_u32(scale_bits.len(), "scale count")?;
        let mut index_metadata = allocation_map;
        index_metadata
            .try_reserve_exact(rank_prefix_bytes)
            .map_err(|_| BackendError::OutOfMemory {
                requested: index_bytes,
            })?;
        for prefix in &rank_prefixes {
            index_metadata.extend_from_slice(&prefix.to_le_bytes());
        }
        debug_assert_eq!(index_metadata.len(), index_bytes);

        let scale_bytes = scale_bits
            .len()
            .checked_mul(core::mem::size_of::<u16>())
            .ok_or_else(|| {
                BackendError::InvalidInput("SALT V2 scale bytes overflow usize".into())
            })?;
        let actual_matches_plan = u64::try_from(payload.len()).ok()
            == Some(planned.payload_bytes())
            && u64::try_from(scale_bytes).ok() == Some(planned.scale_bytes())
            && u64::try_from(map_bytes).ok() == Some(planned.allocation_map_bytes())
            && u64::try_from(rank_prefix_bytes).ok() == Some(planned.rank_prefix_bytes())
            && planned.dense_shadow_bytes() == 0;
        if !actual_matches_plan {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 uploaded buffers disagree with indexed-runtime plan: actual payload={}; scale={scale_bytes}; map={map_bytes}; rank-prefix={rank_prefix_bytes}, planned={planned:?}",
                payload.len()
            )));
        }
        let receipt = SaltV2ResidentAllocationReceipt::new(codec, planned);

        let d_payload = self
            .stream
            .clone_htod(&payload)
            .map_err(|error| alloc_or_backend("upload SALT V2 payload", &error, payload.len()))?;
        let d_scales = self
            .stream
            .clone_htod(&scale_bits)
            .map_err(|error| alloc_or_backend("upload SALT V2 scales", &error, scale_bytes))?;
        let d_index_metadata = if index_metadata.is_empty() {
            None
        } else {
            Some(self.stream.clone_htod(&index_metadata).map_err(|error| {
                alloc_or_backend("upload SALT V2 compact index", &error, index_bytes)
            })?)
        };
        Ok(SaltV2ResidentTensor {
            stream: Arc::clone(&self.stream),
            payload: d_payload,
            scales: d_scales,
            index_metadata: d_index_metadata,
            index_metadata_host: index_metadata,
            tensor_index: None,
            rows,
            columns,
            tile_count: tensor.tiles().len(),
            plane_count,
            codec_tag,
            codec,
            scale_group_size,
            allocation_map_bytes: to_u32(map_bytes, "allocation map bytes")?,
            rank_prefix_count: to_u32(rank_prefixes.len(), "rank prefix count")?,
            terminal_map_value,
            receipt,
        })
    }

    /// Upload a `[rows, columns]` SALT V2 B3 tensor whose every 256-column tile
    /// carries `planes` planes, from its already-packed resident payload (52 B3
    /// bytes per plane-tile, tile-major then plane order) and scale bits (two f16
    /// per plane-tile), as `tritium_format::multiplane_d2::pack_d2_planes_b3_into`
    /// writes them.
    ///
    /// The result is the tensor [`Self::upload_salt_v2`] builds from a
    /// `SaltV2Tensor` of those tiles, byte for byte; this path skips materializing
    /// the tiles, which for a 35B checkpoint is most of the load time.
    ///
    /// # Errors
    /// Rejects columns that are not whole tiles, a plane count outside `1..=3`,
    /// buffers of the wrong length, a shape past the u32 kernel ABI, or a device
    /// allocation failure.
    pub fn upload_salt_v2_b3_uniform(
        &self,
        rows: usize,
        columns: usize,
        planes: usize,
        payload: &[u8],
        scale_bits: &[u16],
    ) -> Result<SaltV2ResidentTensor, BackendError> {
        let invalid = |message: String| BackendError::InvalidInput(message);
        if columns == 0 || !columns.is_multiple_of(SALT_V2_ALLOCATION_TILE_SIZE) || rows == 0 {
            return Err(invalid(format!(
                "uniform SALT V2 tensor {rows}x{columns} is not whole 256-column tiles"
            )));
        }
        let tiles = rows
            .checked_mul(columns / SALT_V2_ALLOCATION_TILE_SIZE)
            .ok_or_else(|| invalid("uniform SALT V2 tile count overflows".into()))?;
        let planned = SaltV2IndexedRuntimeLedger::for_uniform_tiles(
            tiles as u64,
            planes as u64,
            SaltV2Codec::B3,
        )
        .map_err(|error| invalid(format!("uniform SALT V2 plan: {error}")))?;
        if payload.len() as u64 != planned.payload_bytes()
            || scale_bits.len() as u64 * 2 != planned.scale_bytes()
        {
            return Err(invalid(format!(
                "uniform SALT V2 buffers are {} payload / {} scale bytes, expected {} / {}",
                payload.len(),
                scale_bits.len() * 2,
                planned.payload_bytes(),
                planned.scale_bytes()
            )));
        }
        let to_u32 = |value: usize, field: &str| {
            u32::try_from(value)
                .map_err(|_| invalid(format!("SALT V2 {field} exceeds the u32 kernel ABI")))
        };
        to_u32(rows, "row count")?;
        to_u32(columns, "column count")?;
        let map_bytes = usize::try_from(planned.allocation_map_bytes())
            .map_err(|_| invalid("SALT V2 map bytes exceed host usize".into()))?;
        let code = (planes - 1) as u8;
        // Every tile's two-bit map code is `planes - 1`; a byte holds four.
        let mut index_metadata = vec![code | (code << 2) | (code << 4) | (code << 6); map_bytes];
        let mut terminal_map_value = 0u32;
        for tile in map_bytes * 4..tiles {
            terminal_map_value |= u32::from(code) << ((tile - map_bytes * 4) * 2);
        }
        let mut rank_prefixes = 0usize;
        let mut tile = SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES;
        while tile < tiles {
            index_metadata.extend_from_slice(&to_u32(tile * planes, "rank prefix")?.to_le_bytes());
            rank_prefixes += 1;
            tile += SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES;
        }
        debug_assert_eq!(
            index_metadata.len() as u64,
            planned.allocation_map_bytes() + planned.rank_prefix_bytes()
        );
        let receipt = SaltV2ResidentAllocationReceipt::new(SaltV2Codec::B3, planned);
        let d_payload = self
            .stream
            .clone_htod(payload)
            .map_err(|error| alloc_or_backend("upload SALT V2 payload", &error, payload.len()))?;
        let d_scales = self.stream.clone_htod(scale_bits).map_err(|error| {
            alloc_or_backend("upload SALT V2 scales", &error, scale_bits.len() * 2)
        })?;
        let d_index_metadata = if index_metadata.is_empty() {
            None
        } else {
            Some(self.stream.clone_htod(&index_metadata).map_err(|error| {
                alloc_or_backend("upload SALT V2 compact index", &error, index_metadata.len())
            })?)
        };
        Ok(SaltV2ResidentTensor {
            stream: Arc::clone(&self.stream),
            payload: d_payload,
            scales: d_scales,
            index_metadata: d_index_metadata,
            index_metadata_host: index_metadata,
            tensor_index: None,
            rows,
            columns,
            tile_count: tiles,
            plane_count: tiles * planes,
            codec_tag: 1,
            codec: SaltV2Codec::B3,
            scale_group_size: 128,
            allocation_map_bytes: to_u32(map_bytes, "allocation map bytes")?,
            rank_prefix_count: to_u32(rank_prefixes, "rank prefix count")?,
            terminal_map_value,
            receipt,
        })
    }

    /// Execute the deterministic scalar SALT V2 kernel.
    ///
    /// The result streams resident trits through declared-group/plane add-sub-skip
    /// activation accumulators, applies each f16 scale once, then accumulates the
    /// output exactly like the CPU semantic oracle. No dense weight allocation is
    /// made.
    ///
    /// # Errors
    /// Rejects a handle from another CUDA context, an activation length mismatch,
    /// non-finite input/output, launch-bound overflow, or a driver failure.
    pub fn salt_v2_forward_exact(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
    ) -> Result<SaltV2Forward, BackendError> {
        self.salt_v2_forward_impl(tensor, activation, m, SaltV2ForwardMode::Exact)
    }

    /// Execute the SALT V2 fast entry point.
    ///
    /// Where the shape allows it this runs `salt_v2_forward_warp_fast`, which
    /// reduces by warp shuffle instead of replaying the scalar kernel's addition
    /// order, and the receipt is labeled [`SaltV2ForwardMode::FastWarpReduce`].
    /// Results are then close to the CPU reference rather than equal to it.
    ///
    /// Shapes the fast kernel cannot serve fall back to the exact image and are
    /// labeled [`SaltV2ForwardMode::FastAliasesExact`], so a caller can always
    /// tell from the receipt which one answered.
    ///
    /// # Errors
    /// Returns the errors documented by [`Self::salt_v2_forward_exact`].
    pub fn salt_v2_forward_fast(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
    ) -> Result<SaltV2Forward, BackendError> {
        self.salt_v2_forward_impl(tensor, activation, m, SaltV2ForwardMode::FastWarpReduce)
    }

    fn salt_v2_forward_impl(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
        mode: SaltV2ForwardMode,
    ) -> Result<SaltV2Forward, BackendError> {
        let (receipt, output_elements) =
            self.salt_v2_forward_preflight(tensor, activation, m, None, mode)?;
        let output =
            self.salt_v2_forward_launch(tensor, activation, m, output_elements, receipt)?;
        Ok(SaltV2Forward { output, receipt })
    }

    /// Upload a SALT tensor's rows into VRAM as one plane-major buffer, ready for
    /// [`Self::salt_forward`]. Each [`SaltRow`] contributes its `T` planes; a row
    /// with fewer planes than the tensor max is zero-padded (a zeroed TQ2_0 plane
    /// dequantizes to 0, so it is a no-op in the accumulate). The weight is uploaded
    /// once and reused across decode steps — this is the resident-decode wiring of
    /// the SALT kernel, vs the test-only [`Self::salt_mpgemm_dense`] which re-uploads.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] if `rows.len() != n` or a row's `k` disagrees;
    /// [`BackendError::WrongBlockLen`]-style [`BackendError::InvalidInput`] if a plane
    /// is the wrong byte length or `k` exceeds the tiled shared-memory cap.
    pub fn upload_salt(
        &self,
        rows: &[tritium_format::SaltRow],
        n: usize,
        k: usize,
    ) -> Result<SaltResidentLinear, BackendError> {
        if rows.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: rows.len(),
            });
        }
        if k > TILED_K_MAX {
            return Err(BackendError::InvalidInput(format!(
                "SALT decode K={k} exceeds the tiled cap {TILED_K_MAX}"
            )));
        }
        let row_bytes = num_blocks(k) * TQ2_0_BLOCK_BYTES;
        let t_planes = rows.iter().map(|r| r.planes.len()).max().unwrap_or(0);
        for r in rows {
            if r.k != k {
                return Err(BackendError::ShapeMismatch {
                    expected: k,
                    got: r.k,
                });
            }
            for plane in &r.planes {
                if plane.len() != row_bytes {
                    return Err(BackendError::InvalidInput(format!(
                        "SALT plane is {} bytes, expected {row_bytes}",
                        plane.len()
                    )));
                }
            }
        }

        // Plane-major assembly: plane p, then row ni; ragged rows zero-padded.
        let zero_plane = vec![0u8; row_bytes];
        let mut weights = Vec::with_capacity(t_planes * n * row_bytes);
        for p in 0..t_planes {
            for r in rows {
                match r.planes.get(p) {
                    Some(plane) => weights.extend_from_slice(plane),
                    None => weights.extend_from_slice(&zero_plane),
                }
            }
        }
        let device = self
            .stream
            .clone_htod(&weights)
            .map_err(|e| driver_err("htod salt resident weights", &e))?;
        Ok(SaltResidentLinear {
            device: Arc::new(device),
            n,
            k,
            row_bytes,
            t_planes,
        })
    }

    /// Run a resident SALT projection: contract `act` `[M, K]` against the
    /// VRAM-resident plane-major planes of `lin`, returning `[M, N]` row-major.
    /// Same launch as [`Self::salt_mpgemm_dense`] but against the pre-uploaded
    /// weight — no per-call H2D of the planes.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] if `act.len() != m * lin.k`; a driver error
    /// from the allocation, launch, or readback otherwise.
    pub fn salt_forward(
        &self,
        lin: &SaltResidentLinear,
        act: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if act.len() != m * lin.k {
            return Err(BackendError::ShapeMismatch {
                expected: m * lin.k,
                got: act.len(),
            });
        }
        let (n, k) = (lin.n, lin.k);
        if m == 0 || n == 0 {
            return Ok(vec![0.0f32; m * n]);
        }
        let d_act = self
            .stream
            .clone_htod(act)
            .map_err(|e| driver_err("htod salt act", &e))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|e| driver_err("alloc salt out", &e))?;

        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(WARPS_PER_BLOCK), m as u32, 1),
            block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
            shared_mem_bytes: (k * 4) as u32,
        };
        let m_i = m as i32;
        let n_i = n as i32;
        let k_i = k as i32;
        let rb_i = lin.row_bytes as i32;
        let tp_i = lin.t_planes as i32;
        let plane_stride = (n * lin.row_bytes) as i64;

        let mut launch = self.stream.launch_builder(&self.func_salt);
        launch
            .arg(&d_act)
            .arg(lin.device.as_ref())
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&rb_i)
            .arg(&tp_i)
            .arg(&plane_stride);
        // SAFETY: `salt_mpgemm_tiled_f32(const float*, const unsigned char*, float*, int,
        // int, int, int, int, long long)` — args pushed in that order/type; only `d_out`
        // is mutable. `d_act` is `M*K`, the resident weight is `T*N*row_bytes` (built by
        // `upload_salt`), `d_out` is `M*N`; the grid covers `M` rows × `ceil(N/WARPS_PER_BLOCK)`
        // warp-columns with in-kernel `mi>=m`/`ni>=n` guards, and `K*4` shared matches the
        // kernel's `extern __shared__ float[K]`. Host scalars outlive the launch.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch salt resident", &e))?;
        }
        let mut out = vec![0.0f32; m * n];
        self.stream
            .memcpy_dtoh(&d_out, &mut out)
            .map_err(|e| driver_err("dtoh salt resident out", &e))?;
        Ok(out)
    }

    /// SALT multi-plane dense GEMM (v0.4.0 P1): contract `act` `[M, K]` against
    /// `t_planes` stacked TQ2_0 planes (`weights`, **plane-major** — plane `p`, row
    /// `ni` at `p*N*row_bytes + ni*row_bytes`), reading each block's f16 scale and
    /// summing `Σ_p scale_p·tmatmul(t_p)`. Matches [`tritium_format::dequant_salt_row`]
    /// → fp32 matmul within 1e-4. This is the kernel-correctness entry point;
    /// [`Self::salt_forward`] wires the same launch into the resident decode path.
    #[cfg(test)]
    pub(super) fn salt_mpgemm_dense(
        &self,
        act: &[f32],
        weights: &[u8],
        m: usize,
        n: usize,
        k: usize,
        t_planes: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let row_bytes = num_blocks(k) * TQ2_0_BLOCK_BYTES;
        assert_eq!(
            weights.len(),
            t_planes * n * row_bytes,
            "weights len mismatch"
        );
        assert_eq!(act.len(), m * k, "act len mismatch");

        let d_act = self
            .stream
            .clone_htod(act)
            .map_err(|e| driver_err("htod act", &e))?;
        let d_w = self
            .stream
            .clone_htod(weights)
            .map_err(|e| driver_err("htod salt weights", &e))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|e| driver_err("alloc salt out", &e))?;

        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(WARPS_PER_BLOCK), m as u32, 1),
            block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
            shared_mem_bytes: (k * 4) as u32,
        };
        let m_i = m as i32;
        let n_i = n as i32;
        let k_i = k as i32;
        let rb_i = row_bytes as i32;
        let tp_i = t_planes as i32;
        let plane_stride = (n * row_bytes) as i64;

        let mut launch = self.stream.launch_builder(&self.func_salt);
        launch
            .arg(&d_act)
            .arg(&d_w)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&rb_i)
            .arg(&tp_i)
            .arg(&plane_stride);
        // SAFETY: `salt_mpgemm_tiled_f32` declares (const float*, const unsigned char*,
        // float*, int, int, int, int, int, long long) — pushed here in that exact order
        // and type. Only `d_out` is mutable. Buffers are sized `M*K` / `T*N*row_bytes` /
        // `M*N` above; the grid covers `M` rows × `ceil(N/WARPS_PER_BLOCK)` warp-columns
        // with in-kernel `mi>=m`/`ni>=n` guards, and the `K*4` shared request matches the
        // kernel's `extern __shared__ float[K]`. All host scalars outlive the launch.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch salt_mpgemm", &e))?;
        }
        let mut out = vec![0.0f32; m * n];
        self.stream
            .memcpy_dtoh(&d_out, &mut out)
            .map_err(|e| driver_err("dtoh salt out", &e))?;
        Ok(out)
    }

    /// The fused W1.58A8 path on the IMMA int8 tensor cores: quantize `act` to
    /// per-token int8 **on device**, contract against the [`TernaryFormat::I2sInt8`]
    /// weights with `mma.m16n8k32`, and fold both the per-token activation scale and
    /// the per-channel `weight_scales` into the `f32` output — all without an extra
    /// host pass or an H2D round-trip of the quantized activations.
    ///
    /// Validation mirrors the spec default's: `act`/`out`/`weight_scales` lengths vs
    /// `shape`, the buffer's `[N, K]` geometry, and that the buffer is an I2sInt8
    /// packing. Empty `M`/`N` is a no-op.
    ///
    /// # Errors
    /// [`BackendError::ShapeMismatch`] / [`BackendError::UnsupportedFormat`] on bad
    /// inputs; device failures via the cudarc error mapping.
    pub(super) fn imma_with_act_quant(
        &self,
        act: &[f32],
        weights: &dyn DeviceBuffer,
        weight_scales: &[f32],
        shape: GemmShape,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let buf = weights
            .as_any()
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| BackendError::InvalidInput("buffer is not a CudaBuffer".into()))?;
        let Stride::I2sInt8 { num_ktiles } = buf.stride else {
            return Err(BackendError::UnsupportedFormat(buf.format));
        };

        let GemmShape { m, n, k } = shape;
        if buf.n != n || buf.k != k {
            return Err(BackendError::ShapeMismatch {
                expected: buf.n * buf.k,
                got: n * k,
            });
        }
        if act.len() != m * k {
            return Err(BackendError::ShapeMismatch {
                expected: m * k,
                got: act.len(),
            });
        }
        if weight_scales.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: weight_scales.len(),
            });
        }
        if out.len() != m * n {
            return Err(BackendError::ShapeMismatch {
                expected: m * n,
                got: out.len(),
            });
        }
        if m == 0 || n == 0 {
            return Ok(());
        }

        // --- Upload activations; alloc the on-device int8 quant + per-token scale. ---
        let d_act = self
            .stream
            .clone_htod(act)
            .map_err(|e| alloc_or_backend("upload act (htod)", &e, act.len() * 4))?;
        let mut d_qact = self
            .stream
            .alloc_zeros::<i8>(m * k)
            .map_err(|e| alloc_or_backend("alloc qact", &e, m * k))?;
        let mut d_act_scale = self
            .stream
            .alloc_zeros::<f32>(m)
            .map_err(|e| alloc_or_backend("alloc act_scale", &e, m * 4))?;
        let d_wscale = self
            .stream
            .clone_htod(weight_scales)
            .map_err(|e| alloc_or_backend("upload weight_scales (htod)", &e, n * 4))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|e| alloc_or_backend("alloc out", &e, m * n * 4))?;

        let m_i = m as i32;
        let n_i = n as i32;
        let k_i = k as i32;
        let num_ktiles_i = num_ktiles as i32;

        // --- Step 1: per-token int8 absmax quant (one block per row). ---
        {
            let cfg = LaunchConfig {
                grid_dim: (m as u32, 1, 1),
                block_dim: (ACT_QUANT_THREADS, 1, 1),
                shared_mem_bytes: 0, // the kernel's reduction buffer is static __shared__
            };
            let mut launch = self.stream.launch_builder(&self.func_act_quant);
            launch
                .arg(&d_act)
                .arg(&mut d_qact)
                .arg(&mut d_act_scale)
                .arg(&m_i)
                .arg(&k_i);
            // SAFETY: `launch` is `unsafe` — args are not type-checked against the
            // kernel. `act_quant_int8_per_token(const float*, signed char*, float*,
            // int, int)` is fed exactly: `d_act` (f32 [M,K], read), `d_qact` (i8
            // [M,K], written), `d_act_scale` (f32 [M], written), then `m`, `k`. The
            // grid is `M` blocks of `ACT_QUANT_THREADS` (matching the kernel's
            // `ACT_QUANT_THREADS` static shared reduction). All buffers were sized
            // against `shape`; host scalars outlive the launch.
            #[allow(unsafe_code)]
            unsafe {
                launch
                    .launch(cfg)
                    .map_err(|e| driver_err("launch act_quant", &e))?;
            }
        }

        // --- Step 2: IMMA int8 contraction, folding both scales into `out`. ---
        // Rust images resolve precompiled tile symbols. The default backend
        // compiles non-anchor tiles with NVRTC. Both use the same launch ABI.
        let tile = self.resolve_imma_tile(shape);
        let func = self.imma_function_for_tile(tile)?;
        self.launch_imma_tile(
            &func,
            tile,
            &d_qact,
            buf.device.as_ref(),
            &d_act_scale,
            &d_wscale,
            &mut d_out,
            m_i,
            n_i,
            k_i,
            num_ktiles_i,
        )?;

        self.stream
            .memcpy_dtoh(&d_out, out)
            .map_err(|e| driver_err("download out (dtoh)", &e))?;

        Ok(())
    }

    /// Launch the IMMA contraction kernel `func` (rendered/compiled for `tile`) with
    /// the launch geometry `tile` dictates: a grid of `ceil(N/tile_n) ×
    /// ceil(M/tile_m)` blocks of `tile.warps · 32` threads. The kernel's staging is
    /// static `__shared__`, so `shared_mem_bytes` stays 0. Argument order/types are
    /// identical for the AOT and every JIT tile (the codegen pins the signature).
    ///
    /// # Errors
    /// The cudarc launch error, mapped to [`BackendError::Backend`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_imma_tile(
        &self,
        func: &CudaFunction,
        tile: TileConfig,
        d_qact: &CudaSlice<i8>,
        d_weights: &CudaSlice<u8>,
        d_act_scale: &CudaSlice<f32>,
        d_wscale: &CudaSlice<f32>,
        d_out: &mut CudaSlice<f32>,
        m_i: i32,
        n_i: i32,
        k_i: i32,
        num_ktiles_i: i32,
    ) -> Result<(), BackendError> {
        launch_imma_tile_on(
            &self.stream,
            func,
            tile,
            d_qact,
            d_weights,
            d_act_scale,
            d_wscale,
            d_out,
            m_i,
            n_i,
            k_i,
            num_ktiles_i,
        )
    }
}

/// Free-function IMMA tile launch (ADR 0026 Track P): callable from the
/// resident model's prefill dispatch (`CudaDecodeModel` holds no backend
/// handle, only the shared stream).
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_imma_tile_on(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    tile: TileConfig,
    d_qact: &CudaSlice<i8>,
    d_weights: &CudaSlice<u8>,
    d_act_scale: &CudaSlice<f32>,
    d_wscale: &CudaSlice<f32>,
    d_out: &mut CudaSlice<f32>,
    m_i: i32,
    n_i: i32,
    k_i: i32,
    num_ktiles_i: i32,
) -> Result<(), BackendError> {
    {
        let grid_n = (n_i as u32).div_ceil(tile.tile_n as u32);
        let grid_m = (m_i as u32).div_ceil(tile.tile_m as u32);
        let cfg = LaunchConfig {
            grid_dim: (grid_n, grid_m, 1),
            block_dim: (tile.block_threads(), 1, 1),
            shared_mem_bytes: 0, // the kernel's staging is static __shared__
        };
        let mut launch = stream.launch_builder(func);
        launch
            .arg(d_qact)
            .arg(d_weights)
            .arg(d_act_scale)
            .arg(d_wscale)
            .arg(d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&num_ktiles_i);
        // SAFETY: `launch` is `unsafe`. Both the AOT `tq2_0_imma_mpgemm` and every
        // JIT-rendered tile declare the identical signature `(const signed char*,
        // const unsigned char*, const float*, const float*, float*, int, int, int,
        // int)` (the codegen pins it), fed here in that exact order/type: `d_qact`
        // (i8 [M,K]), `d_weights` (I2sInt8 tile bytes, validated to the packed length
        // in `upload_weights`), `d_act_scale` (f32 [M]), `d_wscale` (f32 [N]),
        // `d_out` (f32 [M,N], the only mutable operand), then `m,n,k,num_ktiles`. The
        // grid covers `ceil(M/tile_m)·ceil(N/tile_n)` blocks; the kernel
        // bounds-checks every global (`gm<m`, `gn<n`, `kt<num_ktiles`) and addresses
        // the weight tiles with `num_ktiles`, the stride cached in the buffer. Host
        // scalars outlive the launch.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| driver_err("launch tq2_0_imma (tiled)", &e))?;
        }
        Ok(())
    }
}

impl CudaBackend {
    /// The autotune cache key for an IMMA launch of `shape` on this device.
    fn imma_cache_key(&self, shape: GemmShape) -> CacheKey {
        CacheKey {
            arch: self.sm_arch.clone(),
            dtype: IMMA_DTYPE_TAG,
            bucket: ShapeBucket::from_shape(shape),
            cuda_version: self.cuda_version,
        }
    }

    /// Resolve the winning [`TileConfig`] for `shape`: memoised in memory, seeded from
    /// the on-disk autotune cache (and a device tile search on a cold cache) via
    /// [`tune_or_load`].
    ///
    /// On any device-side hiccup during the search the policy falls back to
    /// [`TileConfig::AOT_EQUIVALENT`] (the guaranteed-correct anchor) without caching
    /// it, so correctness is never at risk — only performance. Because every tile is
    /// numerically identical, the resolved tile choice never affects the result.
    pub(super) fn resolve_imma_tile(&self, shape: GemmShape) -> TileConfig {
        let key = self.imma_cache_key(shape);
        if let Some(t) = self
            .tuned_tiles
            .lock()
            .expect("tuned_tiles poisoned")
            .get(&key)
        {
            return *t;
        }
        let dir = cache_dir();
        // The candidate-invariant probe state (operands, host reference, device
        // uploads) is built ONCE per shape — review M2: recomputing the O(m·n·k)
        // host reference per candidate made a cold 2B4T tune ~17× more expensive
        // (~12 min release / hours in a dev-profile test binary).
        if let Some(tile) = crate::autotune::load_cached(&dir, &key) {
            self.tuned_tiles
                .lock()
                .expect("tuned_tiles poisoned")
                .insert(key, tile);
            return tile;
        }
        {
            eprintln!(
                "tritium-cuda: autotune sweep for {}x{}xk{} (m-bucket {}) — one-time, \
                 winners persist in {}",
                shape.m,
                shape.n,
                shape.k,
                ShapeBucket::from_shape(shape).m_log2,
                dir.display(),
            );
        }
        let probe = match self.build_imma_probe(shape) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("tritium-cuda: autotune probe setup failed ({e}); using the AOT tile");
                return TileConfig::AOT_EQUIVALENT;
            }
        };
        // The device-side evaluation half: resolve and launch each candidate on this shape,
        // validate it against the (pre-computed) host reference, and time it.
        let tile = tune_or_load(
            &dir,
            &key,
            |cand| self.evaluate_candidate(cand, &probe),
            |e| eprintln!("tritium-cuda: autotune cache write failed ({e}); continuing un-cached"),
        );
        self.tuned_tiles
            .lock()
            .expect("tuned_tiles poisoned")
            .insert(key, tile);
        tile
    }

    /// Evaluate one candidate `tile` against a pre-built [`ImmaProbe`]:
    /// Resolve it, launch once for correctness against the probe's host
    /// reference, and time it. A compile/launch failure or a bit-mismatch
    /// marks the candidate incorrect (rejected), never aborting the search.
    fn evaluate_candidate(&self, tile: TileConfig, probe: &ImmaProbe) -> CandidateResult {
        match self.try_evaluate_candidate(tile, probe) {
            Ok(r) => r,
            Err(_) => CandidateResult {
                correct: false,
                seconds: f64::INFINITY,
            },
        }
    }

    /// Build the candidate-INVARIANT half of a tune sweep once per shape:
    /// deterministic operands, the exact host reference, and the device
    /// uploads (review M2 — this used to run per candidate, ~17× the cost).
    fn build_imma_probe(&self, shape: GemmShape) -> Result<ImmaProbe, BackendError> {
        let GemmShape { m, n, k } = shape;
        // Guard against degenerate buckets (M=0 etc.): use at least one row/col/tile.
        let m = m.max(1);
        let n = n.max(1);
        let k = k.div_ceil(IMMA_K).max(1) * IMMA_K; // round K up to a whole k-tile

        // Deterministic int8 activations, ternary weights, and scales for the probe.
        let qact: Vec<i8> = (0..m * k).map(|i| ((i % 5) as i8) - 2).collect();
        let act_scale: Vec<f32> = (0..m).map(|i| 0.5 + (i % 3) as f32 * 0.25).collect();
        let wscale: Vec<f32> = (0..n).map(|j| 1.0 + (j % 4) as f32 * 0.5).collect();
        let trits: Vec<i8> = (0..n * k).map(|i| ((i % 3) as i8) - 1).collect();

        // Host reference: exact int32 contraction folded by the two scales in the
        // kernel's EXACT association ((float)acc * wscale * act_scale — unified with
        // the dp4a family, ADR 0026 bit-identity contract), so a correct tile matches
        // bit-for-bit (the acceptance check is to_bits-strict). Threaded over rows:
        // the largest bucket (m=2048, n=6912, k=2560) is ~36G MACs — ~8 s single-
        // threaded in release, minutes in a dev-profile test binary.
        let mut reference = vec![0.0f32; m * n];
        let threads = std::thread::available_parallelism().map_or(1, |p| p.get());
        let rows_per = m.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in reference.chunks_mut(rows_per * n).enumerate() {
                let qact = &qact;
                let trits = &trits;
                let wscale = &wscale;
                let act_scale = &act_scale;
                scope.spawn(move || {
                    let mi0 = chunk_idx * rows_per;
                    for (r, out_row) in out_chunk.chunks_mut(n).enumerate() {
                        let mi = mi0 + r;
                        for (ni, out) in out_row.iter_mut().enumerate() {
                            let mut acc: i64 = 0;
                            for ki in 0..k {
                                acc += qact[mi * k + ki] as i64 * trits[ni * k + ki] as i64;
                            }
                            *out = acc as f32 * wscale[ni] * act_scale[mi];
                        }
                    }
                });
            }
        });

        // Pack the weights into the I2sInt8 tile layout the kernel expects.
        let packed = pack_i2s_int8_tiles(&trits, n, k);

        // Upload operands once; every candidate launches over the same buffers.
        Ok(ImmaProbe {
            m,
            n,
            k,
            reference,
            d_qact: self
                .stream
                .clone_htod(&qact)
                .map_err(|e| driver_err("autotune upload qact", &e))?,
            d_weights: self
                .stream
                .clone_htod(&packed)
                .map_err(|e| driver_err("autotune upload weights", &e))?,
            d_act_scale: self
                .stream
                .clone_htod(&act_scale)
                .map_err(|e| driver_err("autotune upload act_scale", &e))?,
            d_wscale: self
                .stream
                .clone_htod(&wscale)
                .map_err(|e| driver_err("autotune upload wscale", &e))?,
        })
    }

    /// Fallible inner body of [`evaluate_candidate`]; any `Err` is folded to an
    /// "incorrect" candidate by the caller.
    fn try_evaluate_candidate(
        &self,
        tile: TileConfig,
        probe: &ImmaProbe,
    ) -> Result<CandidateResult, BackendError> {
        let ImmaProbe {
            m,
            n,
            k,
            reference,
            d_qact,
            d_weights,
            d_act_scale,
            d_wscale,
        } = probe;
        let (m, n, k) = (*m, *n, *k);
        let mut d_out = self
            .stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|e| driver_err("autotune alloc out", &e))?;

        let num_ktiles_i = (k / IMMA_K) as i32;
        let func = self.imma_function_for_tile(tile)?;

        // One correctness launch + readback.
        self.launch_imma_tile(
            &func,
            tile,
            d_qact,
            d_weights,
            d_act_scale,
            d_wscale,
            &mut d_out,
            m as i32,
            n as i32,
            k as i32,
            num_ktiles_i,
        )?;
        let mut got = vec![0.0f32; m * n];
        self.stream
            .memcpy_dtoh(&d_out, &mut got)
            .map_err(|e| driver_err("autotune dtoh", &e))?;
        self.stream
            .synchronize()
            .map_err(|e| driver_err("autotune sync", &e))?;

        // Bit-strict since the epilogue unification (ADR 0026 Track P step 1):
        // every rendered tile computes the exact i32 contraction + the one
        // canonical float fold, so a correct candidate matches the host
        // reference to the bit — imma_close's tolerance band retired here.
        let correct = got
            .iter()
            .zip(reference)
            .all(|(&g, &r)| g.to_bits() == r.to_bits());
        if !correct {
            return Ok(CandidateResult {
                correct: false,
                seconds: f64::INFINITY,
            });
        }

        // Time a few repetitions and take the MINIMUM: external contention (a
        // desktop compositor, another process) only ever inflates a launch's
        // wall-clock, so min-of-N is the noise-robust estimator of a tile's true
        // cost — a median can crown the wrong winner on a busy GPU and the cache
        // then pins that mistake. The gate only requires that the *winner* be
        // correct, not that timings be reproducible to the nanosecond.
        const REPS: usize = 8;
        let mut times = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let start = std::time::Instant::now();
            self.launch_imma_tile(
                &func,
                tile,
                d_qact,
                d_weights,
                d_act_scale,
                d_wscale,
                &mut d_out,
                m as i32,
                n as i32,
                k as i32,
                num_ktiles_i,
            )?;
            self.stream
                .synchronize()
                .map_err(|e| driver_err("autotune timing sync", &e))?;
            times.push(start.elapsed().as_secs_f64());
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let seconds = times[0];
        Ok(CandidateResult {
            correct: true,
            seconds,
        })
    }

    /// Resolve the IMMA kernel [`CudaFunction`] for `tile`.
    ///
    /// The anchor is always embedded. Oxide builds look up the other
    /// precompiled Rust specializations in the same module. The default
    /// backend compiles those tiles with NVRTC on first use. Both cache
    /// the resolved function for the lifetime of this backend.
    ///
    /// The returned [`CudaFunction`] is `Arc`-backed and holds its owning
    /// [`CudaModule`] alive internally, so it stays valid after the cache lock is
    /// dropped.
    ///
    /// # Errors
    /// [`BackendError::InvalidInput`] for an invalid tile; [`BackendError::Backend`]
    /// on an nvrtc compile or module-load failure.
    pub(super) fn imma_function_for_tile(
        &self,
        tile: TileConfig,
    ) -> Result<CudaFunction, BackendError> {
        // Common-shape fast path: the AOT-equivalent tile is the embedded cubin.
        if tile == TileConfig::AOT_EQUIVALENT {
            return Ok(self.func_imma.clone());
        }
        if let Some((_, f)) = self.imma_jit.lock().expect("imma_jit poisoned").get(&tile) {
            return Ok(f.clone());
        }
        #[cfg(oxide_imma)]
        let (module, func) = {
            let (_, name) = crate::autotune::native_tiles()
                .find(|(t, _)| *t == tile)
                .ok_or_else(|| {
                    BackendError::InvalidInput(format!("unsupported Oxide IMMA tile {tile:?}"))
                })?;
            let func = self
                ._imma_module
                .load_function(name)
                .map_err(|e| driver_err("resolve specialized Oxide IMMA", &e))?;
            (Arc::clone(&self._imma_module), func)
        };
        #[cfg(not(oxide_imma))]
        let (module, func) = self.imma_jit_function(tile)?;
        let mut guard = self.imma_jit.lock().expect("imma_jit poisoned");
        // Another thread may have raced us between the unlock above and here; keep
        // whichever entry is present (both are numerically identical), and return its
        // function so every caller observes the same handle.
        let (_, f) = guard.entry(tile).or_insert((module, func));
        Ok(f.clone())
    }

    /// JIT-compile + load the IMMA kernel for `tile` (no process cache); returns the
    /// owning module plus the freshly resolved [`CudaFunction`]. Used by
    /// [`imma_function_for_tile`] and, directly, by the cold-vs-warm determinism test.
    ///
    /// # Errors
    /// [`BackendError::InvalidInput`] / [`BackendError::Backend`] as
    /// [`compile_imma`] / module load report.
    #[cfg(any(not(oxide_imma), test))]
    pub(super) fn imma_jit_function(
        &self,
        tile: TileConfig,
    ) -> Result<(Arc<CudaModule>, CudaFunction), BackendError> {
        let ptx = compile_imma(tile, IMMA_JIT_ARCH)?;
        let module = self
            .stream
            .context()
            .load_module(ptx)
            .map_err(|e| driver_err("load JIT IMMA module", &e))?;
        let func = module
            .load_function(JIT_KERNEL_NAME)
            .map_err(|e| driver_err("resolve JIT IMMA kernel", &e))?;
        Ok((module, func))
    }
}

/// The weight-dtype tag the IMMA path keys its autotune cache under (the I2sInt8
/// packing). Distinct from the add-only `tq2_0` path so the two never share a tuned
/// tile (they have different kernels entirely).
#[cfg(not(oxide_imma))]
const IMMA_DTYPE_TAG: &str = "i2sint8";
#[cfg(oxide_imma)]
const IMMA_DTYPE_TAG: &str = concat!("oxide-", env!("TRITIUM_IMMA_IMAGE"));

/// The virtual arch the JIT path renders for: `compute_80`, matching the AOT IMMA
/// PTX target (`build.rs`'s `IMMA_MIN_ARCH`). nvrtc emits forward-compatible PTX
/// that the driver JITs to the present device, exactly as the AOT PTX is loaded —
/// so a JIT'd tile and the AOT cubin for the *same* tile go through the identical
/// driver back-end and produce bit-identical SASS/output (the cold==warm gate).
#[cfg(any(not(oxide_imma), test))]
const IMMA_JIT_ARCH: &str = "compute_80";
const CUDARC_BINDING_CUDA_MAJOR: u32 = 13;

/// Format CUDA's 16-byte driver UUID exactly like `nvidia-smi` so receipts from
/// inside and outside a container can bind the same physical device.
pub(super) fn format_cuda_physical_id(ordinal: usize, bytes: [u8; 16]) -> String {
    format!(
        "cuda:{ordinal}:GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

/// Read the device compute capability and format it as an `sm_XY` tag for the
/// autotune cache key. Falls back to the IMMA floor `sm_80` if the query fails (the
/// kernel needs sm_80+ regardless, so this is the most conservative correct default).
/// The tensor-core SALT V2 GEMM's entry points, with their module kept alive.
#[derive(Clone, Debug)]
pub(super) struct SaltMmaKernels {
    _module: Arc<CudaModule>,
    pub(super) split_act: CudaFunction,
    pub(super) rows16: CudaFunction,
    pub(super) rows64: CudaFunction,
    pub(super) imma16: CudaFunction,
    /// Version 2 of the int8 GEMM: the activation split, then the GEMM for at
    /// most 8 and 16 activation rows.
    pub(super) imma2_split: CudaFunction,
    pub(super) imma2_rows8: CudaFunction,
    pub(super) imma2_rows16: CudaFunction,
    pub(super) reduce: CudaFunction,
}

impl SaltMmaKernels {
    fn load(ctx: &Arc<CudaContext>) -> Result<Self, BackendError> {
        let module = ctx
            .load_module(Ptx::from_src(SALT_V2_MMA_PTX))
            .map_err(|e| driver_err("load salt_v2_mma ptx", &e))?;
        let get = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| driver_err("resolve tensor-core SALT V2 kernel", &e))
        };
        let rows64 = get(KERNEL_NAME_SALT_V2_MMA_ROWS64)?;
        // The 64-row variant stages its activation tile above the 48 KiB default.
        rows64
            .set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                salt_v2_mma_shared_bytes(SALT_V2_MMA_ROWS_MAX) as i32,
            )
            .map_err(|e| driver_err("raise tensor-core SALT V2 shared memory", &e))?;
        let rows16 = get(KERNEL_NAME_SALT_V2_MMA_ROWS16)?;
        // Half the unified L1/shared array as shared memory: two blocks' staged
        // activation tiles fit, and the rest caches payload words.
        rows16
            .set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                50,
            )
            .map_err(|e| driver_err("set tensor-core SALT V2 carveout", &e))?;
        // The v2 int8 GEMM uses no shared memory: all of the unified array as L1,
        // which caches the fragments every block of a launch reads.
        let imma2 = |name: &str| {
            let function = get(name)?;
            function
                .set_attribute(
                    sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    0,
                )
                .map_err(|e| driver_err("set int8 tensor-core SALT V2 carveout", &e))?;
            Ok::<_, BackendError>(function)
        };
        Ok(Self {
            split_act: get(KERNEL_NAME_SALT_V2_MMA_SPLIT_ACT)?,
            rows16,
            rows64,
            imma16: get(KERNEL_NAME_SALT_V2_IMMA_ROWS16)?,
            imma2_split: get(KERNEL_NAME_SALT_V2_IMMA2_SPLIT_ACT)?,
            imma2_rows8: imma2(KERNEL_NAME_SALT_V2_IMMA2_ROWS8)?,
            imma2_rows16: imma2(KERNEL_NAME_SALT_V2_IMMA2_ROWS16)?,
            reduce: get(KERNEL_NAME_SALT_V2_MMA_REDUCE)?,
            _module: module,
        })
    }
}

/// Dynamic shared memory of the tensor-core GEMM variant that serves `rows`
/// activation rows: one staged activation tile of 16 or 64 rows. Mirrors
/// `mma_rows` in `salt_v2_mma.cu`.
pub(super) const fn salt_v2_mma_shared_bytes(rows: u32) -> u32 {
    // kActStride halves per staged row, hi and lo, two bytes each.
    let row_bytes = (256 + 16) * 2 * 2;
    if rows <= 16 {
        16 * row_bytes
    } else {
        64 * row_bytes
    }
}

fn query_sm_arch(ctx: &Arc<CudaContext>) -> String {
    match ctx.compute_capability() {
        Ok((major, minor)) => format!("sm_{major}{minor}"),
        Err(_) => "sm_80".to_owned(),
    }
}

/// Query the CUDA driver version via `cuDriverGetVersion` (e.g. `13030` for 13.3),
/// used as the autotune cache invalidation axis. Returns `0` if the query fails,
/// which still keys a stable (if uninformative) cache slot.
pub(super) fn query_driver_version() -> u32 {
    let mut version: core::ffi::c_int = 0;
    // SAFETY: `cuDriverGetVersion` writes a single `int` through the supplied
    // pointer and returns a `CUresult`; `version` is a live local `c_int` that
    // outlives the call. cudarc's `fallback-dynamic-loading` resolves the symbol from
    // the dlopen'd `libcuda` (the same driver the rest of the backend uses). The crate
    // forbids unsafe by default; this scoped allow mirrors the kernel-launch sites.
    #[allow(unsafe_code)]
    let res = unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) };
    if res == cudarc::driver::sys::CUresult::CUDA_SUCCESS && version >= 0 {
        version as u32
    } else {
        0
    }
}

pub(super) fn cuda_driver_major(version: u32) -> Option<u32> {
    if version == 0 {
        None
    } else {
        Some(version / 1000)
    }
}

fn warn_if_cuda_driver_outside_bound_major(version: u32) {
    let Some(major) = cuda_driver_major(version) else {
        eprintln!(
            "tritium-cuda: warning: could not query CUDA driver version; cudarc is bound to cuda-13020"
        );
        return;
    };
    if major != CUDARC_BINDING_CUDA_MAJOR {
        eprintln!(
            "tritium-cuda: warning: CUDA driver version {version} is outside CUDA {CUDARC_BINDING_CUDA_MAJOR}.x; cudarc is bound to cuda-13020, so driver ABI drift may surface as launch/load errors"
        );
    }
}

/// Which add-only kernel a launch should use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AddKernel {
    /// One thread per output element — the v0.10 kernel; general fallback.
    Simple,
    /// One warp per output, shared-mem staged activations — the decode path.
    Tiled,
}

impl CudaBackend {
    /// Pure structural payload/workspace planning without creating a GPU context.
    /// Numerical validation, actual driver/device support and physical-memory
    /// qualification remain required at initialization/upload/execution.
    pub fn plan_tensor_metadata(
        metadata: tritium_spec::TensorMetadata<'_>,
    ) -> Result<Option<tritium_spec::TensorUploadPlan>, BackendError> {
        semantic::CudaTensor::plan(metadata)
    }
    /// Pure encoded-source/native-envelope planning; no device initialization.
    /// Host staging and bounded explicit scratch are declared; allocator/driver/
    /// pinned transfer overhead and execution resources remain excluded/unknown.
    pub fn plan_tensor_stream(
        metadata: tritium_spec::TensorMetadata<'_>,
        encoding: tritium_spec::TensorStreamEncoding,
    ) -> Result<Option<tritium_spec::TensorStreamPlan>, BackendError> {
        semantic::CudaTensor::stream_plan(metadata, encoding)
    }
}

impl TernaryBackend for CudaBackend {
    fn resident_delta_mixer(
        &self,
        geometry: tritium_spec::DeltaMixerGeometry,
        weights: tritium_spec::DeltaMixerWeights<'_>,
        limits: tritium_spec::DecoderLimits,
        max_device_payload_bytes: usize,
    ) -> Result<Option<Box<dyn tritium_spec::ResidentDeltaMixer>>, BackendError> {
        delta_mixer::create(self, geometry, weights, limits, max_device_payload_bytes)
    }
    fn request_resident_decoder(
        &mut self,
        max_device_payload_bytes: usize,
    ) -> Result<(), BackendError> {
        if max_device_payload_bytes == 0 {
            return Err(BackendError::InvalidInput(
                "resident decoder payload ceiling must be positive".into(),
            ));
        }
        self.resident_decoder_budget = Some(max_device_payload_bytes);
        Ok(())
    }
    fn resident_decoder_requested(&self) -> bool {
        self.resident_decoder_budget.is_some()
    }
    fn resident_decoder_payload_limit(&self) -> Option<usize> {
        self.resident_decoder_budget
    }

    fn decoder_payload_plan(
        &self,
        metadata: tritium_spec::DecoderAllocationMetadata<'_>,
        limits: tritium_spec::DecoderLimits,
    ) -> Result<Option<tritium_spec::DecoderPayloadPlan>, BackendError> {
        Self::plan_decoder_metadata(metadata, limits).map(Some)
    }
    fn resident_decoder(
        self: Arc<Self>,
        graph: tritium_spec::DecoderGraph<'_>,
        limits: tritium_spec::DecoderLimits,
    ) -> Result<Option<Box<dyn tritium_spec::ResidentDecoder>>, BackendError> {
        decoder::create(self, graph, limits)
    }
    fn resident_deltanet(
        &self,
        geometry: tritium_spec::DeltaNetGeometry,
    ) -> Result<Option<Box<dyn tritium_spec::ResidentDeltaNet>>, BackendError> {
        geometry.elements()?;
        // Unsupported valid geometry differs from allocation/driver failures.
        if geometry.value_head_dim > 1024
            || [
                geometry.value_heads,
                geometry.key_head_dim,
                geometry.group_size,
            ]
            .into_iter()
            .any(|n| u32::try_from(n).is_err())
            || geometry.key_head_dim > u32::MAX as usize / (2 * core::mem::size_of::<f32>())
        {
            return Ok(None);
        }
        let threads = self
            .func_deltanet_step
            .max_threads_per_block()
            .map_err(|error| driver_err("query DeltaNet block limit", &error))?;
        let shared = self
            .stream
            .context()
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
            .map_err(|error| driver_err("query DeltaNet shared memory limit", &error))?;
        let static_shared = self
            .func_deltanet_step
            .shared_size_bytes()
            .map_err(|error| driver_err("query DeltaNet static shared memory", &error))?;
        let grid = self
            .stream
            .context()
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)
            .map_err(|error| driver_err("query DeltaNet grid limit", &error))?;
        if threads <= 0 || shared < 0 || static_shared < 0 || grid <= 0 {
            return Err(BackendError::Backend(
                "invalid DeltaNet kernel/device limits".into(),
            ));
        }
        if geometry.value_head_dim > threads as usize
            || geometry.value_heads > grid as usize
            || 2 * geometry.key_head_dim * core::mem::size_of::<f32>() + static_shared as usize
                > shared as usize
        {
            return Ok(None);
        }
        self.new_deltanet_state(
            geometry.value_heads,
            geometry.key_head_dim,
            geometry.value_head_dim,
            geometry.group_size,
        )
        .map(|state| Some(Box::new(state) as Box<dyn tritium_spec::ResidentDeltaNet>))
    }

    fn tensor_caps(
        &self,
        tensor: tritium_spec::TensorView<'_>,
    ) -> Result<Option<tritium_spec::TensorCaps>, BackendError> {
        semantic::CudaTensor::caps(tensor)
    }

    fn tensor_upload_plan(
        &self,
        metadata: tritium_spec::TensorMetadata<'_>,
    ) -> Result<Option<tritium_spec::TensorUploadPlan>, BackendError> {
        Self::plan_tensor_metadata(metadata)
    }

    fn upload_tensor(
        &self,
        tensor: tritium_spec::TensorView<'_>,
    ) -> Result<Box<dyn DeviceBuffer>, BackendError> {
        semantic::CudaTensor::upload(self, tensor)
    }
    fn tensor_stream_plan(
        &self,
        metadata: tritium_spec::TensorMetadata<'_>,
        encoding: tritium_spec::TensorStreamEncoding,
    ) -> Result<Option<tritium_spec::TensorStreamPlan>, BackendError> {
        Self::plan_tensor_stream(metadata, encoding)
    }
    fn upload_tensor_stream(
        &self,
        source: &dyn tritium_spec::TensorStreamSource,
    ) -> Result<Box<dyn DeviceBuffer>, BackendError> {
        semantic::CudaTensor::upload_stream(self, source)
    }

    fn matmul(&self, p: tritium_spec::TensorMatmul<'_>) -> Result<(), BackendError> {
        semantic::CudaTensor::matmul(self, p)
    }
    fn try_tensor_swiglu(&self, p: tritium_spec::TensorSwiGlu<'_>) -> Result<bool, BackendError> {
        semantic::swiglu::forward(self, p)
    }

    fn resident_attention(
        &self,
        geometry: tritium_spec::AttentionGeometry,
        limits: tritium_spec::AttentionLimits,
    ) -> Result<Option<Box<dyn tritium_spec::ResidentAttention>>, BackendError> {
        attention::create(self, geometry, limits)
    }

    fn embed_rows(
        &self,
        tensor: &dyn DeviceBuffer,
        ids: &[usize],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        semantic::CudaTensor::embed(self, tensor, ids, out)
    }

    fn device_id(&self) -> &str {
        &self.device_id
    }

    fn physical_device_id(&self) -> &str {
        &self.physical_device_id
    }

    /// Opt into the downcast hook so the runner can recover `&CudaBackend` from its
    /// `&dyn TernaryBackend` and build a [`CudaDecodeModel`] (the device-resident
    /// decode fast path, v0.3.1).
    fn as_concrete(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn capabilities(&self) -> DeviceCaps {
        // total_memory is left at its default (unknown): the contract permits 0 and
        // the runtime does not rely on the figure here. Both packings this backend
        // consumes are advertised so the runtime can route either kernel here.
        DeviceCaps::new("cuda", self.device_name.clone())
            .with_features(vec!["tq2_0".to_owned(), "i2s_int8".to_owned()])
    }

    fn upload_weights(
        &self,
        packed: &[u8],
        shape: GemmShape,
        format: TernaryFormat,
    ) -> Result<Box<dyn DeviceBuffer>, BackendError> {
        let GemmShape { n, k, .. } = shape;

        // Each format has its own packed byte length and addressing stride; TQ1_0
        // is not a GPU packing here.
        let (expected, stride) = match format {
            TernaryFormat::Tq2_0 => {
                let row_bytes = Self::row_bytes(k);
                (n * row_bytes, Stride::Tq2_0 { row_bytes })
            }
            // A2: entropy-dense rows consumed natively by the tq1 decode
            // kernels (the host mpgemm path rejects this format — the
            // resident decoder is TQ1's only consumer in v1).
            TernaryFormat::Tq1_0 => {
                let row_bytes = num_blocks(k) * tritium_format::TQ1_0_BLOCK_BYTES;
                (n * row_bytes, Stride::Tq1_0 { row_bytes })
            }
            TernaryFormat::I2sInt8 => {
                // The IMMA tile interleave (see `tritium_format::convert_i2s_to_int8`):
                // `ceil(N/IMMA_N) · ceil(K/IMMA_K) · IMMA_WTILE_BYTES` bytes.
                let num_ntiles = n.div_ceil(IMMA_N);
                let num_ktiles = k.div_ceil(IMMA_K);
                (
                    num_ntiles * num_ktiles * IMMA_WTILE_BYTES,
                    Stride::I2sInt8 { num_ktiles },
                )
            }
            other => return Err(BackendError::UnsupportedFormat(other)),
        };

        if packed.len() != expected {
            return Err(BackendError::InvalidInput(format!(
                "packed len {} != expected {expected} for shape {shape:?} ({format:?})",
                packed.len()
            )));
        }

        // htod copy of the packed bytes. A driver OOM here is reported as such.
        let device = self.stream.clone_htod(packed).map_err(|e| {
            if is_oom(&e) {
                BackendError::OutOfMemory {
                    requested: expected,
                }
            } else {
                driver_err("upload weights (htod)", &e)
            }
        })?;

        Ok(Box::new(CudaBuffer {
            device: Arc::new(device),
            n,
            k,
            format,
            stride,
            bytes: packed.len(),
        }))
    }

    fn mpgemm(&self, p: MpGemm<'_>) -> Result<(), BackendError> {
        let MpGemm {
            act,
            weights,
            scales,
            shape,
            format,
            out,
        } = p;
        // Auto-select the add-only kernel by shape (decode → tiled), then run it.
        // All validation + the launch live in `mpgemm_kernel`.
        let kernel = Self::select_add_kernel(shape.m, shape.k);
        self.mpgemm_kernel(act, weights, scales, shape, format, out, kernel)
    }

    fn mpgemm_projected_vjp(&self, p: MpGemmProjectedVjp<'_>) -> Result<(), BackendError> {
        let MpGemmProjectedVjp {
            act,
            weights,
            scales,
            grad_output,
            shape,
            format,
            grad_act,
            grad_projected_weight,
            grad_bias,
        } = p;
        let GemmShape { m, n, k } = shape;
        let mk = m
            .checked_mul(k)
            .ok_or_else(|| BackendError::InvalidInput("M*K element count overflows".to_owned()))?;
        let nk = n
            .checked_mul(k)
            .ok_or_else(|| BackendError::InvalidInput("N*K element count overflows".to_owned()))?;
        let mn = m
            .checked_mul(n)
            .ok_or_else(|| BackendError::InvalidInput("M*N element count overflows".to_owned()))?;
        let lengths = [
            (act.len(), mk),
            (scales.len(), n),
            (grad_output.len(), mn),
            (grad_act.len(), mk),
            (grad_projected_weight.len(), nk),
        ];
        if let Some(&(got, expected)) = lengths.iter().find(|(got, expected)| got != expected) {
            return Err(BackendError::ShapeMismatch { expected, got });
        }
        if let Some(values) = grad_bias.as_ref()
            && values.len() != n
        {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: values.len(),
            });
        }
        if format != TernaryFormat::Tq2_0 {
            return Err(BackendError::UnsupportedFormat(format));
        }
        let buffer = weights
            .as_any()
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| BackendError::InvalidInput("buffer is not a CudaBuffer".to_owned()))?;
        if buffer.format != format || buffer.n != n || buffer.k != k {
            return Err(BackendError::InvalidInput(
                "packed CUDA weight metadata does not match projected VJP geometry".to_owned(),
            ));
        }
        let Stride::Tq2_0 { row_bytes } = buffer.stride else {
            return Err(BackendError::UnsupportedFormat(buffer.format));
        };

        Self::check_grad_launch_bounds(m, n, k)?;
        grad_act.fill(0.0);
        grad_projected_weight.fill(0.0);
        if m == 0 || n == 0 {
            if let Some(values) = grad_bias {
                values.fill(0.0);
            }
            return Ok(());
        }
        if k == 0 {
            if let Some(values) = grad_bias {
                for (ni, value) in values.iter_mut().enumerate() {
                    *value = grad_output.chunks_exact(n).map(|row| row[ni]).sum::<f32>();
                }
            }
            return Ok(());
        }

        let d_act = self
            .stream
            .clone_htod(act)
            .map_err(|error| driver_err("projected_vjp htod act", &error))?;
        let d_scales = self
            .stream
            .clone_htod(scales)
            .map_err(|error| driver_err("projected_vjp htod scales", &error))?;
        let d_grad_output = self
            .stream
            .clone_htod(grad_output)
            .map_err(|error| driver_err("projected_vjp htod grad_output", &error))?;
        let mut d_grad_act = self
            .stream
            .alloc_zeros::<f32>(mk)
            .map_err(|error| driver_err("projected_vjp alloc grad_act", &error))?;
        let mut d_grad_projected_weight = self
            .stream
            .alloc_zeros::<f32>(nk)
            .map_err(|error| driver_err("projected_vjp alloc grad_projected_weight", &error))?;
        let mut d_grad_bias = if grad_bias.is_some() {
            Some(
                self.stream
                    .alloc_zeros::<f32>(n)
                    .map_err(|error| driver_err("projected_vjp alloc grad_bias", &error))?,
            )
        } else {
            None
        };

        let (mi, ni, ki, row_bytes_i32) = (
            i32::try_from(m).map_err(|_| {
                BackendError::InvalidInput("projected VJP M does not fit i32".to_owned())
            })?,
            i32::try_from(n).map_err(|_| {
                BackendError::InvalidInput("projected VJP N does not fit i32".to_owned())
            })?,
            i32::try_from(k).map_err(|_| {
                BackendError::InvalidInput("projected VJP K does not fit i32".to_owned())
            })?,
            i32::try_from(row_bytes).map_err(|_| {
                BackendError::InvalidInput(
                    "projected VJP packed row byte count does not fit i32".to_owned(),
                )
            })?,
        );
        let mut grad_act_launch = self.stream.launch_builder(&self.func_projected_grad_a);
        grad_act_launch
            .arg(&d_grad_output)
            .arg(buffer.device.as_ref())
            .arg(&d_scales)
            .arg(&mut d_grad_act)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki)
            .arg(&row_bytes_i32);
        #[allow(unsafe_code)]
        // SAFETY: validated buffers cover M*N, packed N rows, N scales and M*K
        // outputs. Kernel guards flat M*K index and decodes only K trits.
        unsafe {
            grad_act_launch
                .launch(Self::elementwise_cfg(mk))
                .map_err(|error| driver_err("launch tq2_projected_grad_a", &error))?;
        }

        let mut grad_weight_launch = self.stream.launch_builder(&self.func_projected_grad_weight);
        grad_weight_launch
            .arg(&d_grad_output)
            .arg(&d_act)
            .arg(&mut d_grad_projected_weight)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        #[allow(unsafe_code)]
        // SAFETY: validated buffers cover M*N, M*K and N*K. Kernel guards N*K.
        unsafe {
            grad_weight_launch
                .launch(Self::elementwise_cfg(nk))
                .map_err(|error| driver_err("launch linear_grad_projected_weight", &error))?;
        }

        if let Some(device_bias) = d_grad_bias.as_mut() {
            self.bias_backward_dev(&d_grad_output, device_bias, m, n)?;
        }
        self.stream
            .memcpy_dtoh(&d_grad_act, grad_act)
            .map_err(|error| driver_err("projected_vjp dtoh grad_act", &error))?;
        self.stream
            .memcpy_dtoh(&d_grad_projected_weight, grad_projected_weight)
            .map_err(|error| driver_err("projected_vjp dtoh grad_projected_weight", &error))?;
        if let (Some(device_bias), Some(host_bias)) = (d_grad_bias.as_ref(), grad_bias) {
            self.stream
                .memcpy_dtoh(device_bias, host_bias)
                .map_err(|error| driver_err("projected_vjp dtoh grad_bias", &error))?;
        }
        Ok(())
    }

    /// CUDA override of the fused W1.58A8 path. For an [`TernaryFormat::I2sInt8`]
    /// buffer this drives the on-device quant + IMMA int8 kernel
    /// ([`imma_with_act_quant`](CudaBackend::imma_with_act_quant)), dropping the
    /// host quant pass + the H2D round-trip the spec default would do. For a TQ2_0
    /// buffer (no int8 tensor-core path) it defers to the spec default — host
    /// per-token quant → [`mpgemm`](TernaryBackend::mpgemm) (add-only kernel) → fold
    /// — so both packings are served and the override stays within the `mpgemm`
    /// tolerance of that default (ADR 0005's "fused == host-A8" gate).
    ///
    /// # Errors
    /// As [`imma_with_act_quant`](CudaBackend::imma_with_act_quant) /
    /// [`mpgemm`](TernaryBackend::mpgemm) document, plus
    /// [`BackendError::InvalidInput`] if the buffer is not a CUDA buffer.
    fn mpgemm_with_act_quant(&self, p: MpGemm<'_>) -> Result<(), BackendError> {
        let MpGemm {
            act,
            weights,
            scales: weight_scales,
            shape,
            format,
            out,
        } = p;
        let buf = weights
            .as_any()
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| BackendError::InvalidInput("buffer is not a CudaBuffer".into()))?;
        match buf.format {
            TernaryFormat::I2sInt8 => {
                self.imma_with_act_quant(act, weights, weight_scales, shape, out)
            }
            // TQ2_0 (and anything else uploadable) → the host-quant default, which
            // delegates to the add-only `mpgemm`. `format` must agree with the
            // buffer; the default's `mpgemm` re-checks it.
            _ => {
                self.default_mpgemm_with_act_quant(act, weights, weight_scales, shape, format, out)
            }
        }
    }
}

/// Free function holding the spec's default `mpgemm_with_act_quant` body, so the
/// CUDA override can fall back to it for non-IMMA (TQ2_0) buffers without losing
/// the on-device IMMA path for I2sInt8. It is the literal host-A8 reference:
/// per-token int8 absmax quant on the host, then [`TernaryBackend::mpgemm`], then
/// fold the per-token scale — identical to [`tritium_spec`]'s provided default and
/// to the v0.20 caller-side quant.
impl CudaBackend {
    pub(super) fn default_mpgemm_with_act_quant(
        &self,
        act: &[f32],
        weights: &dyn DeviceBuffer,
        weight_scales: &[f32],
        shape: GemmShape,
        format: TernaryFormat,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let GemmShape { m, n, k } = shape;
        if act.len() != m * k {
            return Err(BackendError::ShapeMismatch {
                expected: m * k,
                got: act.len(),
            });
        }
        if out.len() != m * n {
            return Err(BackendError::ShapeMismatch {
                expected: m * n,
                got: out.len(),
            });
        }
        if weight_scales.len() != n {
            return Err(BackendError::ShapeMismatch {
                expected: n,
                got: weight_scales.len(),
            });
        }

        // Per-token int8 absmax quant kept in f32 (the f32 `mpgemm` consumes it
        // directly), plus the per-token dequant multiplier. Matches the spec default
        // / `tritium-nn::ops::act_quant` (round-half-to-even, clamp [-128, 127]).
        let mut q = vec![0.0_f32; m * k];
        let mut act_scale = vec![0.0_f32; m];
        quantize_act_int8_host(act, m, k, &mut q, &mut act_scale);

        self.mpgemm(MpGemm {
            act: &q,
            weights,
            scales: weight_scales,
            shape,
            format,
            out,
        })?;

        // Fold the per-token activation scale: out[m,n] *= act_scale[m].
        for (row, &s) in out.chunks_exact_mut(n).zip(act_scale.iter()) {
            for v in row {
                *v *= s;
            }
        }
        Ok(())
    }
}

/// Symmetric int8 activation-quant positive cap (`Qp`). Matches
/// `tritium_spec`'s `A8_QB` / `tritium-nn::ops::act_quant::QB` and the device
/// `act_quant_int8_per_token` kernel.
const A8_QB: f32 = 127.0;

/// Host per-token int8 absmax quant — the fallback used by
/// [`CudaBackend::default_mpgemm_with_act_quant`] for TQ2_0 buffers. A verbatim copy
/// of `tritium_spec::quantize_act_int8` (which cannot be imported — it is private to
/// that crate). The fused-vs-default gate keeps the two from drifting: the IMMA
/// device quant, this host copy, and the spec copy all reproduce the same int8
/// values, pinned by `act_quant` parity in the spec's own `act_quant_golden` test.
pub(super) fn quantize_act_int8_host(
    act: &[f32],
    m: usize,
    k: usize,
    q_out: &mut [f32],
    scale_out: &mut [f32],
) {
    for r in 0..m {
        let row = &act[r * k..r * k + k];
        let mut gamma = 0.0_f32;
        for &v in row {
            let a = v.abs();
            if a > gamma {
                gamma = a;
            }
        }
        let out_row = &mut q_out[r * k..r * k + k];
        if gamma == 0.0 {
            for q in out_row.iter_mut() {
                *q = 0.0;
            }
            scale_out[r] = 0.0;
            continue;
        }
        let s = A8_QB / gamma;
        for (q, &v) in out_row.iter_mut().zip(row) {
            *q = (v * s).round_ties_even().clamp(-128.0, A8_QB);
        }
        scale_out[r] = gamma / A8_QB;
    }
}

/// The IMMA conformance tolerance the autotune correctness check uses (relative,
/// matching ADR 0002's `1e-4`). A candidate tile whose output lands outside this band
/// `TRITIUM_IMMA_TUNE` policy (ADR 0026 Track P step 3).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ImmaTunePolicy {
    Tune,
    Load,
    Off,
}

/// Candidate-invariant tune-probe state: deterministic operands uploaded
/// once, plus the exact host reference every candidate is bit-compared to
/// (review M2 — previously rebuilt per candidate at O(m·n·k)).
struct ImmaProbe {
    m: usize,
    n: usize,
    k: usize,
    reference: Vec<f32>,
    d_qact: CudaSlice<i8>,
    d_weights: CudaSlice<u8>,
    d_act_scale: CudaSlice<f32>,
    d_wscale: CudaSlice<f32>,
}

/// Pack an `[N, K]` ternary weight matrix (`i8` codes in `{-1,0,+1}`, row-major) into
/// the IMMA `I2sInt8` tile layout the kernel reads (the same interleave
/// `tritium_format::convert_i2s_to_int8` produces): `ceil(N/8) · ceil(K/32)` tiles of
/// 64 bytes, tile `(nt, kt)` at flat byte offset `(nt·num_ktiles + kt)·64`, each tile
/// 8×32 codes in `(n_in_tile, k_in_tile)` row-major, 4 codes/byte (low pair = first
/// element), `code = trit + 1`. Padding rows/cols past `n`/`k` carry trit 0 (code 1),
/// which contributes nothing to the int32 sum.
///
/// Used only by the autotune probe (it generates its own weights), so it packs the
/// tile layout directly rather than round-tripping the block-striped I2_S payload.
pub(super) fn pack_i2s_int8_tiles(trits: &[i8], n: usize, k: usize) -> Vec<u8> {
    let num_ntiles = n.div_ceil(IMMA_N);
    let num_ktiles = k.div_ceil(IMMA_K);
    let mut out = vec![0u8; num_ntiles * num_ktiles * IMMA_WTILE_BYTES];
    for nt in 0..num_ntiles {
        for kt in 0..num_ktiles {
            let tile0 = (nt * num_ktiles + kt) * IMMA_WTILE_BYTES;
            // 256 codes per tile in (n_in_tile, k_in_tile) row-major order.
            for e in 0..(IMMA_N * IMMA_K) {
                let n_in_tile = e / IMMA_K;
                let k_in_tile = e % IMMA_K;
                let gn = nt * IMMA_N + n_in_tile;
                let gk = kt * IMMA_K + k_in_tile;
                // In-range → real trit; padding → 0.
                let trit = if gn < n && gk < k {
                    trits[gn * k + gk]
                } else {
                    0
                };
                let code = (trit + 1) as u8; // {-1,0,1} -> {0,1,2}
                let byte = tile0 + e / 4;
                let shift = 2 * (e % 4);
                out[byte] |= code << shift;
            }
        }
    }
    out
}

/// Heuristic: did this driver error come from an allocation running out of memory?
pub(super) fn is_oom(err: &DriverError) -> bool {
    // `DriverError`'s Display includes the CUDA status string; the out-of-memory
    // status renders as "out of memory". This keeps us off the unstable numeric
    // status value while still classifying the common case.
    format!("{err}")
        .to_ascii_lowercase()
        .contains("out of memory")
}

/// Classify an allocation/copy failure as OOM (with the requested byte count) or a
/// generic backend error.
pub(super) fn alloc_or_backend(context: &str, err: &DriverError, requested: usize) -> BackendError {
    if is_oom(err) {
        BackendError::OutOfMemory { requested }
    } else {
        driver_err(context, err)
    }
}

/// Construct the backend on device 0 for the runtime registry.
///
/// Returns `Err` (which the registry logs and skips) when no CUDA device is
/// available — the expected case on cpu-only machines that still link this crate.
pub(super) fn init_cuda() -> Result<Box<dyn TernaryBackend>, BackendError> {
    Ok(Box::new(CudaBackend::new(0)?))
}

// Self-register into the runtime's distributed slice, but only with the `cuda`
// feature. `linkme`'s `distributed_slice` expands to a `#[link_section]` static
// that trips the `unsafe_code` lint, hence the scoped allow (same pattern as
// `tritium-runtime`'s own registrations).
#[allow(unsafe_code)]
#[linkme::distributed_slice(tritium_runtime::BACKENDS)]
static CUDA: BackendEntry = BackendEntry {
    name: "cuda",
    init: init_cuda,
};
