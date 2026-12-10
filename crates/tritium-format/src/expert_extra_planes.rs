//! Per-expert extra ternary planes: the `expert-extra-planes` extension of the
//! Qwen4 ternary checkpoint (`tritium.qwen4-ternary-ptq-safetensors-v2`), and the
//! ragged SALT V2 B3 expert stack it loads into.
//!
//! **Why.** A layer's routed experts are stored as one multi-plane D2 stack with a
//! single plane count `P` ([`crate::multiplane_d2`]). A third plane cuts an
//! expert's weight error energy about 7x (and, on layers 11-23 with routing
//! forced, the model's KL 5.6x), but giving it to every expert of a layer costs
//! one plane of all 256 experts. Traffic is skewed, so a plane spent on the experts
//! the router uses most buys more quality per byte.
//!
//! **On disk.** For each layer that has extra planes, beside the unchanged
//! `P`-plane stacks `mlp.experts.{gate_up_proj,down_proj}.{trits_d2,scales}`:
//!
//! * `mlp.experts.extra_plane_slots`, `I32 [E]`: the slot of expert `e`'s extra
//!   planes, or `-1` ([`NO_EXTRA_PLANE`]). The non-negative entries are exactly
//!   `0..n` once each, where `n` is the number of experts with extra planes
//!   (writers use ascending expert order, readers accept any bijection);
//! * `mlp.experts.gate_up_proj.extra_plane.{trits_d2,scales}`,
//!   `[X, n, 2I, H / 4]` / `[X, n, 2I, H / 128]`, and
//!   `mlp.experts.down_proj.extra_plane.{trits_d2,scales}`,
//!   `[X, n, H, I / 4]` / `[X, n, H, I / 128]`: the `X` extra planes of the
//!   expert in each slot, the same D2 codes and f16 G128 scales as the stack.
//!
//! The manifest lists `"expert-extra-planes"` in `extensions` and carries
//! `"expert_extra_planes": {"planes": X, "experts_by_layer": [[e, ...], ...]}`
//! (one ascending list per decoder layer, empty for none). `P + X <= 3`.
//!
//! **Meaning.** An expert with a slot has `P + X` planes: the stack's `P`, then the
//! slot's `X`, and its weight is `sum_p scale_p * trit_p` accumulated in f32 in
//! that plane order -- exactly a `P + X`-plane D2 tensor ([`merged_expert_d2`]).
//! The `P` stack planes of such an expert are the first planes of a joint
//! `P + X`-plane fit, not a `P`-plane fit, so a reader that ignored the extension
//! would run a degraded expert; that is why readers refuse unknown extensions.
//! Every other expert has its `P` planes.
//!
//! **Resident.** The stack and the extra planes load into ONE ragged SALT V2 B3
//! tensor: the rows of an expert with a slot carry `P + X` plane-tiles per
//! 256-column tile, every other row `P` ([`pack_expert_b3_into`],
//! [`RaggedB3Index`]). The row-stream kernels already derive each row's plane
//! tiles from the allocation map, so the grouped expert GEMVs (decode and the
//! batched prefill) run the extra planes with no other change and stay
//! bit-identical to each other.

use crate::multiplane_d2::{
    MULTIPLANE_B3_TILE_BYTES, MULTIPLANE_TILE, MultiplaneD2Error, MultiplaneD2Shape,
    dequantize_d2_planes, pack_d2_planes_b3_into,
};
use crate::salt_v2_package::SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES;

/// The manifest extension name.
pub const EXPERT_EXTRA_PLANES_EXTENSION: &str = "expert-extra-planes";

/// Slot-map entry of an expert without extra planes.
pub const NO_EXTRA_PLANE: i32 = -1;

/// Layer-relative name of the expert -> slot map.
pub const EXTRA_PLANE_SLOTS_TENSOR: &str = "mlp.experts.extra_plane_slots";

/// Suffix of an expert projection's extra-plane stem
/// (`mlp.experts.gate_up_proj` + this, then `.trits_d2` / `.scales`).
pub const EXTRA_PLANE_SUFFIX: &str = ".extra_plane";

/// A malformed extra-plane description.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExpertExtraPlanesError {
    /// A slot-map entry that is neither `-1` nor a slot below the slot count.
    SlotOutOfRange {
        /// The expert.
        expert: usize,
        /// Its entry.
        slot: i64,
    },
    /// A slot used by two experts, or an expert listed twice.
    Duplicate {
        /// The slot (or expert) seen twice.
        index: usize,
    },
    /// An expert id at or past the expert count.
    ExpertOutOfRange {
        /// The expert.
        expert: usize,
        /// The expert count.
        experts: usize,
    },
    /// Base plus extra planes outside `1..=3`, or no extra plane.
    PlaneCount {
        /// Planes of the stack.
        base: usize,
        /// Extra planes.
        extra: usize,
    },
    /// A per-row plane count outside `1..=3`.
    RowPlanes {
        /// The row.
        row: usize,
        /// Its plane count.
        planes: u8,
    },
    /// A buffer or geometry of the wrong size.
    Length {
        /// What disagrees.
        what: &'static str,
        /// Expected size.
        expected: usize,
        /// Actual size.
        got: usize,
    },
    /// The underlying D2 tensor is malformed.
    D2(MultiplaneD2Error),
}

impl core::fmt::Display for ExpertExtraPlanesError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SlotOutOfRange { expert, slot } => {
                write!(f, "expert {expert} has extra-plane slot {slot}")
            }
            Self::Duplicate { index } => write!(f, "slot or expert {index} appears twice"),
            Self::ExpertOutOfRange { expert, experts } => {
                write!(f, "expert {expert} is not below the expert count {experts}")
            }
            Self::PlaneCount { base, extra } => write!(
                f,
                "{base} stack planes + {extra} extra planes: need at least one extra plane and \
                 at most 3 in all"
            ),
            Self::RowPlanes { row, planes } => {
                write!(f, "row {row} has {planes} planes, expected 1..=3")
            }
            Self::Length {
                what,
                expected,
                got,
            } => write!(f, "{what} is {got}, expected {expected}"),
            Self::D2(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for ExpertExtraPlanesError {}

impl From<MultiplaneD2Error> for ExpertExtraPlanesError {
    fn from(error: MultiplaneD2Error) -> Self {
        Self::D2(error)
    }
}

/// A validated expert -> extra-plane slot map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSlotMap {
    slot_of: Vec<Option<u32>>,
    experts: Vec<u32>,
}

impl ExpertSlotMap {
    /// Validate a stored map (`-1` = no extra planes); `slots.len()` is the
    /// expert count.
    ///
    /// # Errors
    /// An entry below `-1` or at or past the slot count, or a slot used twice.
    pub fn from_slots(slots: &[i32]) -> Result<Self, ExpertExtraPlanesError> {
        let count = slots.iter().filter(|&&slot| slot != NO_EXTRA_PLANE).count();
        let mut experts = vec![u32::MAX; count];
        let mut slot_of = Vec::with_capacity(slots.len());
        for (expert, &slot) in slots.iter().enumerate() {
            if slot == NO_EXTRA_PLANE {
                slot_of.push(None);
                continue;
            }
            let index = usize::try_from(slot)
                .ok()
                .filter(|&index| index < count)
                .ok_or(ExpertExtraPlanesError::SlotOutOfRange {
                    expert,
                    slot: i64::from(slot),
                })?;
            if experts[index] != u32::MAX {
                return Err(ExpertExtraPlanesError::Duplicate { index });
            }
            let id = u32::try_from(expert).map_err(|_| ExpertExtraPlanesError::Length {
                what: "expert count",
                expected: u32::MAX as usize,
                got: slots.len(),
            })?;
            experts[index] = id;
            slot_of.push(Some(slot.cast_unsigned()));
        }
        Ok(Self { slot_of, experts })
    }

    /// The canonical map that gives `experts` (any order) extra planes in
    /// ascending expert order.
    ///
    /// # Errors
    /// An expert at or past `expert_count`, or listed twice.
    pub fn from_experts(
        expert_count: usize,
        experts: &[u32],
    ) -> Result<Self, ExpertExtraPlanesError> {
        let mut sorted = experts.to_vec();
        sorted.sort_unstable();
        let mut slots = vec![NO_EXTRA_PLANE; expert_count];
        for (slot, pair) in sorted.iter().enumerate() {
            let expert = *pair as usize;
            if expert >= expert_count {
                return Err(ExpertExtraPlanesError::ExpertOutOfRange {
                    expert,
                    experts: expert_count,
                });
            }
            if slots[expert] != NO_EXTRA_PLANE {
                return Err(ExpertExtraPlanesError::Duplicate { index: expert });
            }
            slots[expert] = i32::try_from(slot).map_err(|_| ExpertExtraPlanesError::Length {
                what: "slot count",
                expected: i32::MAX as usize,
                got: slot,
            })?;
        }
        Self::from_slots(&slots)
    }

    /// Experts the map covers (`E`).
    #[must_use]
    pub fn expert_count(&self) -> usize {
        self.slot_of.len()
    }

    /// Experts with extra planes (`n`, the slot count).
    #[must_use]
    pub fn len(&self) -> usize {
        self.experts.len()
    }

    /// Whether no expert has extra planes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }

    /// The slot of `expert`'s extra planes.
    #[must_use]
    pub fn slot(&self, expert: usize) -> Option<usize> {
        self.slot_of
            .get(expert)
            .copied()
            .flatten()
            .map(|slot| slot as usize)
    }

    /// The expert in each slot, in slot order.
    #[must_use]
    pub fn experts(&self) -> &[u32] {
        &self.experts
    }

    /// The stored form (`-1` = none), one entry per expert.
    #[must_use]
    pub fn to_slots(&self) -> Vec<i32> {
        self.slot_of
            .iter()
            .map(|slot| slot.map_or(NO_EXTRA_PLANE, u32::cast_signed))
            .collect()
    }
}

/// Geometry of one routed-expert projection: `experts` stacked matrices of
/// `rows_per_expert x cols`, `base_planes` each, plus `extra_planes` for the
/// experts of an [`ExpertSlotMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertStackShape {
    /// Stacked experts `E`.
    pub experts: usize,
    /// Rows of one expert (`2I` for gate_up, `H` for down).
    pub rows_per_expert: usize,
    /// Input columns, a multiple of 256.
    pub cols: usize,
    /// Planes of the stack, `P`.
    pub base_planes: usize,
    /// Planes of each extra slot, `X`.
    pub extra_planes: usize,
}

impl ExpertStackShape {
    /// Validate the geometry.
    ///
    /// # Errors
    /// No extra plane, more than three planes in all, or columns that are not
    /// whole tiles.
    pub fn new(
        experts: usize,
        rows_per_expert: usize,
        cols: usize,
        base_planes: usize,
        extra_planes: usize,
    ) -> Result<Self, ExpertExtraPlanesError> {
        if base_planes == 0 || extra_planes == 0 || base_planes + extra_planes > 3 {
            return Err(ExpertExtraPlanesError::PlaneCount {
                base: base_planes,
                extra: extra_planes,
            });
        }
        MultiplaneD2Shape::new(base_planes + extra_planes, rows_per_expert, cols)?;
        Ok(Self {
            experts,
            rows_per_expert,
            cols,
            base_planes,
            extra_planes,
        })
    }

    /// The stack as one `[P, E * rows, cols]` D2 tensor.
    ///
    /// # Errors
    /// Never for a validated shape; kept fallible for the shape constructor.
    pub fn base(self) -> Result<MultiplaneD2Shape, ExpertExtraPlanesError> {
        Ok(MultiplaneD2Shape::new(
            self.base_planes,
            self.experts * self.rows_per_expert,
            self.cols,
        )?)
    }

    /// The extra planes of `slots` experts as one `[X, slots * rows, cols]` D2
    /// tensor.
    ///
    /// # Errors
    /// Never for a validated shape.
    pub fn extra(self, slots: usize) -> Result<MultiplaneD2Shape, ExpertExtraPlanesError> {
        Ok(MultiplaneD2Shape::new(
            self.extra_planes,
            slots * self.rows_per_expert,
            self.cols,
        )?)
    }

    /// Planes of `expert` under `map`.
    #[must_use]
    pub fn expert_planes(self, map: &ExpertSlotMap, expert: usize) -> usize {
        if map.slot(expert).is_some() {
            self.base_planes + self.extra_planes
        } else {
            self.base_planes
        }
    }

    /// Resident B3 payload bytes of the whole ragged stack under `map`.
    #[must_use]
    pub fn b3_payload_len(self, map: &ExpertSlotMap) -> usize {
        self.plane_tiles(map) * MULTIPLANE_B3_TILE_BYTES
    }

    /// Resident f16 scale entries of the whole ragged stack under `map`.
    #[must_use]
    pub fn b3_scales_len(self, map: &ExpertSlotMap) -> usize {
        self.plane_tiles(map) * 2
    }

    fn plane_tiles(self, map: &ExpertSlotMap) -> usize {
        let tiles = self.rows_per_expert * (self.cols / MULTIPLANE_TILE);
        (0..self.experts)
            .map(|expert| tiles * self.expert_planes(map, expert))
            .sum()
    }

    fn check(
        self,
        map: &ExpertSlotMap,
        base: (&[u8], &[u16]),
        extra: (&[u8], &[u16]),
    ) -> Result<(MultiplaneD2Shape, MultiplaneD2Shape), ExpertExtraPlanesError> {
        if map.expert_count() != self.experts {
            return Err(ExpertExtraPlanesError::Length {
                what: "slot map",
                expected: self.experts,
                got: map.expert_count(),
            });
        }
        let base_shape = self.base()?;
        let extra_shape = self.extra(map.len())?;
        for (what, expected, got) in [
            ("stack trits", base_shape.d2_len(), base.0.len()),
            ("stack scales", base_shape.scales_len(), base.1.len()),
            ("extra-plane trits", extra_shape.d2_len(), extra.0.len()),
            (
                "extra-plane scales",
                extra_shape.scales_len(),
                extra.1.len(),
            ),
        ] {
            if expected != got {
                return Err(ExpertExtraPlanesError::Length {
                    what,
                    expected,
                    got,
                });
            }
        }
        Ok((base_shape, extra_shape))
    }
}

/// Expert `expert` of a stack as one D2 tensor of `P` planes, or `P + X` (the
/// stack's planes, then its slot's) when it has extra planes: shape, trits
/// `[planes, rows, cols / 4]`, f16 scale bits `[planes, rows, cols / 128]`.
///
/// # Errors
/// Buffers that disagree with `stack` and `map`, or an expert past the stack.
pub fn merged_expert_d2(
    stack: ExpertStackShape,
    map: &ExpertSlotMap,
    base: (&[u8], &[u16]),
    extra: (&[u8], &[u16]),
    expert: usize,
) -> Result<(MultiplaneD2Shape, Vec<u8>, Vec<u16>), ExpertExtraPlanesError> {
    let (base_shape, extra_shape) = stack.check(map, base, extra)?;
    if expert >= stack.experts {
        return Err(ExpertExtraPlanesError::ExpertOutOfRange {
            expert,
            experts: stack.experts,
        });
    }
    let rows = stack.rows_per_expert;
    let planes = stack.expert_planes(map, expert);
    let shape = MultiplaneD2Shape::new(planes, rows, stack.cols)?;
    let row_bytes = shape.d2_row_bytes();
    let groups = shape.groups_per_row();
    let mut trits = Vec::with_capacity(shape.d2_len());
    let mut scales = Vec::with_capacity(shape.scales_len());
    let base_plane_bytes = base_shape.rows * row_bytes;
    let base_plane_scales = base_shape.rows * groups;
    for plane in 0..stack.base_planes {
        let start = plane * base_plane_bytes + expert * rows * row_bytes;
        trits.extend_from_slice(&base.0[start..start + rows * row_bytes]);
        let start = plane * base_plane_scales + expert * rows * groups;
        scales.extend_from_slice(&base.1[start..start + rows * groups]);
    }
    if let Some(slot) = map.slot(expert) {
        let extra_plane_bytes = extra_shape.rows * row_bytes;
        let extra_plane_scales = extra_shape.rows * groups;
        for plane in 0..stack.extra_planes {
            let start = plane * extra_plane_bytes + slot * rows * row_bytes;
            trits.extend_from_slice(&extra.0[start..start + rows * row_bytes]);
            let start = plane * extra_plane_scales + slot * rows * groups;
            scales.extend_from_slice(&extra.1[start..start + rows * groups]);
        }
    }
    Ok((shape, trits, scales))
}

/// Dense f32 weights `[E * rows, cols]` of a stack with extra planes: each
/// expert dequantized from its [`merged_expert_d2`] planes (f32, plane order).
/// This is the host reference of the ragged resident stack.
///
/// # Errors
/// As [`merged_expert_d2`], or a malformed D2 code.
pub fn dequantize_expert_stack(
    stack: ExpertStackShape,
    map: &ExpertSlotMap,
    base: (&[u8], &[u16]),
    extra: (&[u8], &[u16]),
) -> Result<Vec<f32>, ExpertExtraPlanesError> {
    let mut out = Vec::with_capacity(stack.experts * stack.rows_per_expert * stack.cols);
    for expert in 0..stack.experts {
        let (shape, trits, scales) = merged_expert_d2(stack, map, base, extra, expert)?;
        out.extend(dequantize_d2_planes(shape, &trits, &scales)?);
    }
    Ok(out)
}

/// Pack expert `expert` (its `P` or `P + X` planes) into the resident B3 layout,
/// writing exactly [`expert_b3_lens`] payload bytes and scale entries. Experts
/// packed in order and concatenated form the ragged stack, rows in stack order,
/// whose per-row plane counts are [`ragged_row_planes`].
///
/// # Errors
/// As [`merged_expert_d2`], output buffers of the wrong length, a D2 code of 3,
/// or a non-finite scale.
pub fn pack_expert_b3_into(
    stack: ExpertStackShape,
    map: &ExpertSlotMap,
    base: (&[u8], &[u16]),
    extra: (&[u8], &[u16]),
    expert: usize,
    payload: &mut [u8],
    scale_out: &mut [u16],
) -> Result<(), ExpertExtraPlanesError> {
    let (shape, trits, scales) = merged_expert_d2(stack, map, base, extra, expert)?;
    Ok(pack_d2_planes_b3_into(
        shape, &trits, &scales, 0, shape.rows, payload, scale_out,
    )?)
}

/// `(payload bytes, scale entries)` of expert `expert` in the ragged stack.
#[must_use]
pub fn expert_b3_lens(
    stack: ExpertStackShape,
    map: &ExpertSlotMap,
    expert: usize,
) -> (usize, usize) {
    let plane_tiles =
        stack.rows_per_expert * (stack.cols / MULTIPLANE_TILE) * stack.expert_planes(map, expert);
    (plane_tiles * MULTIPLANE_B3_TILE_BYTES, plane_tiles * 2)
}

/// Planes of every row of the ragged stack, in stack order.
#[must_use]
pub fn ragged_row_planes(stack: ExpertStackShape, map: &ExpertSlotMap) -> Vec<u8> {
    (0..stack.experts)
        .flat_map(|expert| {
            let planes = stack.expert_planes(map, expert) as u8;
            std::iter::repeat_n(planes, stack.rows_per_expert)
        })
        .collect()
}

/// The SALT V2 indexed-runtime index of a B3 tensor of full 256-column tiles
/// whose rows carry per-row plane counts: the two-bit allocation map (code
/// `planes - 1` per tile, four tiles per byte, least significant first; the
/// trailing partial byte's codes ride in `terminal_map_value`) followed by one
/// little-endian u32 plane-rank prefix per 256-tile block after the first. This is
/// meant to be the index `upload_salt_v2` builds from the same tiles: the CPU test
/// checks it against a restatement of that builder, and the GPU-only test
/// `salt_v2_ragged_upload` (tritium-cuda) against the upload itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaggedB3Index {
    /// Allocation-map bytes, then the rank prefixes.
    pub index_metadata: Vec<u8>,
    /// Complete allocation-map bytes at the front of `index_metadata`.
    pub allocation_map_bytes: usize,
    /// Rank prefixes after the map.
    pub rank_prefix_count: usize,
    /// Map codes of the tiles past the complete bytes.
    pub terminal_map_value: u32,
    /// Allocation tiles (`rows * cols / 256`).
    pub tiles: usize,
    /// Plane-tiles in all (the payload holds 52 bytes per plane-tile).
    pub present_planes: usize,
}

impl RaggedB3Index {
    /// Build the index of `row_planes.len()` rows of `cols` columns.
    ///
    /// # Errors
    /// Columns that are not whole tiles, or a row plane count outside `1..=3`.
    pub fn new(cols: usize, row_planes: &[u8]) -> Result<Self, ExpertExtraPlanesError> {
        if cols == 0 || !cols.is_multiple_of(MULTIPLANE_TILE) {
            return Err(MultiplaneD2Error::ColumnsNotTileAligned { cols }.into());
        }
        let tiles_per_row = cols / MULTIPLANE_TILE;
        let tiles = row_planes.len() * tiles_per_row;
        let map_bytes = tiles * 2 / 8;
        let mut index_metadata = vec![0u8; map_bytes];
        let mut terminal_map_value = 0u32;
        let mut prefixes = Vec::new();
        let mut present = 0usize;
        let mut tile = 0usize;
        for (row, &planes) in row_planes.iter().enumerate() {
            if !(1..=3).contains(&planes) {
                return Err(ExpertExtraPlanesError::RowPlanes { row, planes });
            }
            let code = planes - 1;
            for _ in 0..tiles_per_row {
                if tile != 0 && tile.is_multiple_of(SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES) {
                    prefixes.push(u32::try_from(present).map_err(|_| {
                        ExpertExtraPlanesError::Length {
                            what: "plane rank",
                            expected: u32::MAX as usize,
                            got: present,
                        }
                    })?);
                }
                let bit = tile * 2;
                if bit < map_bytes * 8 {
                    index_metadata[bit / 8] |= code << (bit % 8);
                } else {
                    terminal_map_value |= u32::from(code) << (bit - map_bytes * 8);
                }
                present += usize::from(planes);
                tile += 1;
            }
        }
        let rank_prefix_count = prefixes.len();
        for prefix in prefixes {
            index_metadata.extend_from_slice(&prefix.to_le_bytes());
        }
        Ok(Self {
            index_metadata,
            allocation_map_bytes: map_bytes,
            rank_prefix_count,
            terminal_map_value,
            tiles,
            present_planes: present,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::salt_v2::SaltV2Codec;
    use crate::salt_v2_package::{
        SaltV2IndexedRuntimeLedger, SaltV2Plane, SaltV2Tensor, SaltV2Tile, pack_salt_v2_plane,
    };
    use half::f16;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    fn f16_bits(value: f32) -> u16 {
        f16::from_f32(value).to_bits()
    }

    fn random_d2(shape: MultiplaneD2Shape, state: &mut u64) -> (Vec<u8>, Vec<u16>) {
        let trits = (0..shape.d2_len())
            .map(|_| {
                let mut byte = 0u8;
                for pair in 0..4 {
                    byte |= ((lcg(state) % 3) as u8) << (pair * 2);
                }
                byte
            })
            .collect();
        let mut scales: Vec<u16> = (0..shape.scales_len())
            .map(|_| f16_bits((lcg(state) % 1000) as f32 / 4096.0 + 0.01))
            .collect();
        // A negative and a zero scale exercise the packer's sign folding.
        scales[1] |= 0x8000;
        scales[2] = 0;
        (trits, scales)
    }

    #[test]
    fn slot_maps_validate_and_round_trip() {
        let map = ExpertSlotMap::from_slots(&[-1, 1, -1, 0, -1]).unwrap();
        assert_eq!(
            (map.expert_count(), map.len(), map.is_empty()),
            (5, 2, false)
        );
        assert_eq!(map.experts(), &[3, 1]);
        assert_eq!(
            (map.slot(1), map.slot(3), map.slot(0)),
            (Some(1), Some(0), None)
        );
        assert_eq!(map.slot(99), None);
        assert_eq!(map.to_slots(), vec![-1, 1, -1, 0, -1]);
        let canonical = ExpertSlotMap::from_experts(5, &[3, 1]).unwrap();
        assert_eq!(canonical.to_slots(), vec![-1, 0, -1, 1, -1]);
        assert!(ExpertSlotMap::from_experts(5, &[]).unwrap().is_empty());
        // Out of range, duplicated, gapped, or below -1.
        for bad in [&[0, 2][..], &[0, 0], &[1, -1], &[-2, 0]] {
            assert!(ExpertSlotMap::from_slots(bad).is_err(), "{bad:?}");
        }
        assert!(ExpertSlotMap::from_experts(4, &[4]).is_err());
        assert!(ExpertSlotMap::from_experts(4, &[1, 1]).is_err());
        // Plane counts: at least one extra, at most three in all.
        assert!(ExpertStackShape::new(4, 2, 256, 2, 1).is_ok());
        assert!(ExpertStackShape::new(4, 2, 256, 2, 2).is_err());
        assert!(ExpertStackShape::new(4, 2, 256, 2, 0).is_err());
        assert!(ExpertStackShape::new(4, 2, 128, 1, 1).is_err());
    }

    /// The ragged stack packs, indexes and dequantizes exactly as the SALT V2
    /// tensor of the same tiles: each expert's rows with its own plane count.
    #[test]
    fn ragged_stack_matches_the_package_tensor_of_the_same_tiles() {
        // 4 experts of 70 rows x 512 columns: 560 tiles, so two rank prefixes.
        let stack = ExpertStackShape::new(4, 70, 512, 2, 1).unwrap();
        let map = ExpertSlotMap::from_slots(&[1, -1, 0, -1]).unwrap();
        let mut state = 11u64;
        let base = random_d2(stack.base().unwrap(), &mut state);
        let extra = random_d2(stack.extra(map.len()).unwrap(), &mut state);
        let base = (base.0.as_slice(), base.1.as_slice());
        let extra = (extra.0.as_slice(), extra.1.as_slice());

        let mut payload = vec![0u8; stack.b3_payload_len(&map)];
        let mut scales = vec![0u16; stack.b3_scales_len(&map)];
        let (mut at_payload, mut at_scales) = (0, 0);
        for expert in 0..stack.experts {
            let (bytes, entries) = expert_b3_lens(stack, &map, expert);
            pack_expert_b3_into(
                stack,
                &map,
                base,
                extra,
                expert,
                &mut payload[at_payload..at_payload + bytes],
                &mut scales[at_scales..at_scales + entries],
            )
            .unwrap();
            at_payload += bytes;
            at_scales += entries;
        }
        assert_eq!((at_payload, at_scales), (payload.len(), scales.len()));
        let row_planes = ragged_row_planes(stack, &map);
        let index = RaggedB3Index::new(stack.cols, &row_planes).unwrap();
        assert_eq!(
            index.present_planes * MULTIPLANE_B3_TILE_BYTES,
            payload.len()
        );

        // The same weights as SALT V2 tiles, built from each expert's merged
        // planes with the packer's sign folding.
        let dense = dequantize_expert_stack(stack, &map, base, extra).unwrap();
        let mut tiles = Vec::new();
        for expert in 0..stack.experts {
            let (shape, trits, plane_scales) =
                merged_expert_d2(stack, &map, base, extra, expert).unwrap();
            assert_eq!(shape.planes, stack.expert_planes(&map, expert));
            for row in 0..shape.rows {
                for tile in 0..2 {
                    let mut planes = Vec::new();
                    for plane in 0..shape.planes {
                        let mut raw = Vec::new();
                        let mut tile_scales = Vec::new();
                        for half in 0..2 {
                            let group = row * 4 + tile * 2 + half;
                            let bits = plane_scales[plane * shape.rows * 4 + group];
                            let magnitude = bits & 0x7fff;
                            tile_scales.push(f16::from_bits(magnitude));
                            for column in 0..128 {
                                let index = row * 512 + tile * 256 + half * 128 + column;
                                let code = (trits[plane * shape.rows * 128 + index / 4]
                                    >> ((index % 4) * 2))
                                    & 3;
                                let trit = code as i8 - 1;
                                raw.push(if magnitude == 0 {
                                    0
                                } else if bits & 0x8000 != 0 {
                                    -trit
                                } else {
                                    trit
                                });
                            }
                        }
                        planes.push(SaltV2Plane::new(raw, tile_scales).unwrap());
                    }
                    tiles.push(SaltV2Tile::new(planes).unwrap());
                }
            }
        }
        let tensor = SaltV2Tensor::new("t", vec![280, 512], tiles).unwrap();
        let mut expected_payload = Vec::new();
        let mut expected_scales = Vec::new();
        let mut rebuilt = vec![0.0f32; 280 * 512];
        // The index `upload_salt_v2` builds from the tiles, restated from its
        // builder in tritium-cuda's `salt_v2_reader_upload.rs` (which stages device
        // buffers as it goes, so it cannot run here). The GPU test
        // `salt_v2_ragged_upload` compares against the real upload.
        let map_bytes = tensor.tiles().len() * 2 / 8;
        let mut expected_index = vec![0u8; map_bytes];
        let mut expected_terminal = 0u32;
        let mut prefixes = Vec::new();
        let mut before = 0u32;
        for (tile_index, tile) in tensor.tiles().iter().enumerate() {
            if tile_index != 0
                && tile_index.is_multiple_of(SALT_V2_INDEXED_RUNTIME_RANK_STRIDE_TILES)
            {
                prefixes.push(before);
            }
            let code = (tile.planes().len() - 1) as u8;
            let bit = tile_index * 2;
            if bit < map_bytes * 8 {
                expected_index[bit / 8] |= code << (bit % 8);
            } else {
                expected_terminal |= u32::from(code) << (bit - map_bytes * 8);
            }
            before += tile.planes().len() as u32;
            for plane in tile.planes() {
                expected_payload
                    .extend(pack_salt_v2_plane(SaltV2Codec::B3, plane.trits()).unwrap());
                expected_scales.extend(plane.scales().iter().map(|scale| scale.to_bits()));
                for (column, trit) in plane.trits().iter().enumerate() {
                    let scale = plane.scales()[column / 128].to_f32();
                    rebuilt[tile_index * 256 + column] += scale * f32::from(trit.get());
                }
            }
        }
        for prefix in &prefixes {
            expected_index.extend_from_slice(&prefix.to_le_bytes());
        }
        assert_eq!(payload, expected_payload);
        assert_eq!(scales, expected_scales);
        assert_eq!(rebuilt, dense);
        assert_eq!(index.index_metadata, expected_index);
        assert_eq!(index.terminal_map_value, expected_terminal);
        assert_eq!(
            (
                index.allocation_map_bytes,
                index.rank_prefix_count,
                index.tiles
            ),
            (map_bytes, 2, 560)
        );
        let ledger = SaltV2IndexedRuntimeLedger::for_tensor(&tensor, SaltV2Codec::B3).unwrap();
        let planned = SaltV2IndexedRuntimeLedger::for_full_tiles(
            index.tiles as u64,
            index.present_planes as u64,
            SaltV2Codec::B3,
        )
        .unwrap();
        assert_eq!(planned, ledger);
        assert_eq!(planned.payload_bytes(), payload.len() as u64);
        assert_eq!(
            SaltV2IndexedRuntimeLedger::for_full_tiles(560, 1120, SaltV2Codec::B3).unwrap(),
            SaltV2IndexedRuntimeLedger::for_uniform_tiles(560, 2, SaltV2Codec::B3).unwrap()
        );
        assert!(SaltV2IndexedRuntimeLedger::for_full_tiles(560, 559, SaltV2Codec::B3).is_err());
        assert!(SaltV2IndexedRuntimeLedger::for_full_tiles(560, 1681, SaltV2Codec::B3).is_err());

        // A hot expert is its stack planes plus its slot's, in that order; a cold
        // one only its stack planes.
        let base_dense = dequantize_d2_planes(stack.base().unwrap(), base.0, base.1).unwrap();
        let extra_dense =
            dequantize_d2_planes(stack.extra(map.len()).unwrap(), extra.0, extra.1).unwrap();
        let per_expert = 70 * 512;
        for expert in 0..4 {
            let range = expert * per_expert..(expert + 1) * per_expert;
            match map.slot(expert) {
                None => assert_eq!(dense[range.clone()], base_dense[range]),
                Some(slot) => {
                    let added: Vec<f32> = base_dense[range.clone()]
                        .iter()
                        .zip(&extra_dense[slot * per_expert..(slot + 1) * per_expert])
                        .map(|(a, b)| a + b)
                        .collect();
                    assert_eq!(dense[range], added[..]);
                }
            }
        }
    }

    /// `P = 1`, `X = 2`, slots out of expert order: an expert with a slot is its
    /// stack plane then its slot's two, exactly the 3-plane tensor the stack and
    /// extra planes were split from (same codes, scales and f32 dequantization).
    #[test]
    fn two_extra_planes_are_the_experts_last_planes() {
        let (experts, rows, cols) = (4, 6, 256);
        let stack = ExpertStackShape::new(experts, rows, cols, 1, 2).unwrap();
        let map = ExpertSlotMap::from_slots(&[1, -1, 0, -1]).unwrap();
        let full = MultiplaneD2Shape::new(3, experts * rows, cols).unwrap();
        let mut state = 17u64;
        let (trits, scales) = random_d2(full, &mut state);
        let (row_bytes, groups) = (full.d2_row_bytes(), full.groups_per_row());
        // Expert `expert`'s rows of plane `plane` of the full tensor.
        let rows_of = |plane: usize, expert: usize| {
            let at = plane * full.rows + expert * rows;
            (
                &trits[at * row_bytes..(at + rows) * row_bytes],
                &scales[at * groups..(at + rows) * groups],
            )
        };
        // The split: plane 0 of every expert is the stack; planes 1 and 2 of the
        // experts with slots, in slot order, are the extra planes.
        let (mut base_trits, mut base_scales) = (Vec::new(), Vec::new());
        for expert in 0..experts {
            let (t, s) = rows_of(0, expert);
            base_trits.extend_from_slice(t);
            base_scales.extend_from_slice(s);
        }
        let (mut extra_trits, mut extra_scales) = (Vec::new(), Vec::new());
        for plane in 1..3 {
            for &expert in map.experts() {
                let (t, s) = rows_of(plane, expert as usize);
                extra_trits.extend_from_slice(t);
                extra_scales.extend_from_slice(s);
            }
        }
        let base = (base_trits.as_slice(), base_scales.as_slice());
        let extra = (extra_trits.as_slice(), extra_scales.as_slice());

        let dense_full = dequantize_d2_planes(full, &trits, &scales).unwrap();
        let dense_base = dequantize_d2_planes(stack.base().unwrap(), base.0, base.1).unwrap();
        let dense = dequantize_expert_stack(stack, &map, base, extra).unwrap();
        let per_expert = rows * cols;
        for expert in 0..experts {
            let planes = stack.expert_planes(&map, expert);
            assert_eq!(planes, if map.slot(expert).is_some() { 3 } else { 1 });
            let (want_trits, want_scales): (Vec<u8>, Vec<u16>) = (0..planes)
                .map(|plane| rows_of(plane, expert))
                .fold((Vec::new(), Vec::new()), |(mut t, mut s), (pt, ps)| {
                    t.extend_from_slice(pt);
                    s.extend_from_slice(ps);
                    (t, s)
                });
            let (shape, merged_trits, merged_scales) =
                merged_expert_d2(stack, &map, base, extra, expert).unwrap();
            assert_eq!(shape.planes, planes);
            assert_eq!(merged_trits, want_trits, "expert {expert} codes");
            assert_eq!(merged_scales, want_scales, "expert {expert} scales");
            let range = expert * per_expert..(expert + 1) * per_expert;
            let reference = if planes == 3 {
                &dense_full
            } else {
                &dense_base
            };
            assert_eq!(dense[range.clone()], reference[range], "expert {expert}");
            assert_eq!(
                expert_b3_lens(stack, &map, expert),
                (rows * planes * MULTIPLANE_B3_TILE_BYTES, rows * planes * 2)
            );
        }
        let want_rows: Vec<u8> = [3u8, 1, 3, 1]
            .iter()
            .flat_map(|&planes| std::iter::repeat_n(planes, rows))
            .collect();
        assert_eq!(ragged_row_planes(stack, &map), want_rows);
    }

    #[test]
    fn trailing_map_codes_ride_in_the_terminal_value() {
        // Five one-tile rows: four codes fill the map byte, the fifth is terminal.
        let index = RaggedB3Index::new(256, &[1, 2, 3, 1, 2]).unwrap();
        assert_eq!(index.allocation_map_bytes, 1);
        assert_eq!(index.index_metadata, vec![0b0010_0100]);
        assert_eq!(index.terminal_map_value, 1);
        assert_eq!(
            (index.tiles, index.present_planes, index.rank_prefix_count),
            (5, 9, 0)
        );
        // Two-tile rows: plane-tile ranks count every tile's planes.
        let index = RaggedB3Index::new(512, &[3; 130]).unwrap();
        assert_eq!(index.rank_prefix_count, 1);
        let prefix = &index.index_metadata[index.allocation_map_bytes..];
        assert_eq!(prefix, (256u32 * 3).to_le_bytes());
    }

    #[test]
    fn malformed_inputs_are_refused() {
        let stack = ExpertStackShape::new(2, 2, 256, 2, 1).unwrap();
        let map = ExpertSlotMap::from_experts(2, &[1]).unwrap();
        let mut state = 3u64;
        let base = random_d2(stack.base().unwrap(), &mut state);
        let extra = random_d2(stack.extra(1).unwrap(), &mut state);
        let short = &extra.0[1..];
        assert!(merged_expert_d2(stack, &map, (&base.0, &base.1), (short, &extra.1), 0).is_err());
        assert!(
            merged_expert_d2(stack, &map, (&base.0, &base.1), (&extra.0, &extra.1), 2).is_err()
        );
        let wrong = ExpertSlotMap::from_experts(3, &[1]).unwrap();
        assert!(
            merged_expert_d2(stack, &wrong, (&base.0, &base.1), (&extra.0, &extra.1), 0).is_err()
        );
        assert!(RaggedB3Index::new(256, &[2, 4]).is_err());
        assert!(RaggedB3Index::new(128, &[2]).is_err());
        let mut payload = vec![0u8; 1];
        let mut scales = vec![0u16; 1];
        assert!(
            pack_expert_b3_into(
                stack,
                &map,
                (&base.0, &base.1),
                (&extra.0, &extra.1),
                1,
                &mut payload,
                &mut scales
            )
            .is_err()
        );
    }
}
