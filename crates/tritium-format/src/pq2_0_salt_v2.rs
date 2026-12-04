//! Lossless transcode of a PQ2_0 matrix into a single-plane SALT V2 tensor.
//!
//! PQ2_0 stores each row as groups of 128 two-bit ternary codes under one f16
//! scale. A SALT V2 allocation tile is 256 coefficients with one f16 scale per
//! 128, so when the row width is a multiple of 256 the two layouts describe the
//! same weights group for group and the transcode changes no value.

use core::fmt;

use half::f16;

use crate::q2_0::{PQ2_0_BLOCK_BYTES, PQ2_0_GROUP_SIZE};
use crate::salt_v2_package::{
    SALT_V2_ALLOCATION_TILE_SIZE, SaltV2PackageError, SaltV2Plane, SaltV2Tensor, SaltV2Tile,
};

/// Why a PQ2_0 matrix could not be expressed as a SALT V2 tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Pq2SaltV2Error {
    /// The row width is zero or not a multiple of the 256-coefficient tile, so
    /// PQ2_0 groups would straddle rows of tiles.
    ColumnsNotTileAligned {
        /// Row width supplied.
        columns: usize,
    },
    /// `rows * columns` overflowed or the payload is not that many PQ2_0 blocks.
    WrongPayloadLen {
        /// Bytes a `rows x columns` PQ2_0 matrix occupies.
        expected: usize,
        /// Bytes supplied.
        got: usize,
    },
    /// A two-bit code was 3, which no ternary tensor contains.
    CodeOutOfRange {
        /// Flat coefficient index of the code.
        index: usize,
    },
    /// A group scale was NaN or infinite.
    NonFiniteScale {
        /// Flat index of the 128-coefficient group.
        group: usize,
    },
    /// The SALT V2 constructors refused the transcoded planes.
    Package(SaltV2PackageError),
}

impl fmt::Display for Pq2SaltV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ColumnsNotTileAligned { columns } => write!(
                f,
                "PQ2_0 row width {columns} is not a positive multiple of {SALT_V2_ALLOCATION_TILE_SIZE}"
            ),
            Self::WrongPayloadLen { expected, got } => {
                write!(f, "PQ2_0 payload is {got} bytes, expected {expected}")
            }
            Self::CodeOutOfRange { index } => {
                write!(f, "PQ2_0 code at coefficient {index} is not ternary")
            }
            Self::NonFiniteScale { group } => {
                write!(f, "PQ2_0 scale of group {group} is not finite")
            }
            Self::Package(error) => write!(f, "SALT V2 refused the transcoded tensor: {error}"),
        }
    }
}

impl std::error::Error for Pq2SaltV2Error {}

impl From<SaltV2PackageError> for Pq2SaltV2Error {
    fn from(error: SaltV2PackageError) -> Self {
        Self::Package(error)
    }
}

/// Transcode a row-major `rows x columns` PQ2_0 matrix into a one-plane SALT V2
/// tensor with group-128 scales and no transform.
///
/// Every decoded weight `trit * scale` is preserved bit for bit, up to the sign
/// of zero. SALT V2 requires canonical scales, so three exact rewrites apply:
/// a negative scale is stored positive with its group's trits negated, `-0.0`
/// becomes `+0.0`, and a zero scale zeroes its group's trits (those weights
/// were already zero).
///
/// # Errors
/// See [`Pq2SaltV2Error`].
pub fn pq2_0_to_salt_v2_tensor(
    name: impl Into<String>,
    rows: usize,
    columns: usize,
    payload: &[u8],
) -> Result<SaltV2Tensor, Pq2SaltV2Error> {
    if columns == 0 || !columns.is_multiple_of(SALT_V2_ALLOCATION_TILE_SIZE) {
        return Err(Pq2SaltV2Error::ColumnsNotTileAligned { columns });
    }
    let groups_per_tile = SALT_V2_ALLOCATION_TILE_SIZE / PQ2_0_GROUP_SIZE;
    let expected = rows
        .checked_mul(columns / PQ2_0_GROUP_SIZE)
        .and_then(|blocks| blocks.checked_mul(PQ2_0_BLOCK_BYTES));
    let expected = match expected {
        Some(expected) if expected == payload.len() && expected != 0 => expected,
        other => {
            return Err(Pq2SaltV2Error::WrongPayloadLen {
                expected: other.unwrap_or(usize::MAX),
                got: payload.len(),
            });
        }
    };
    let tile_bytes = groups_per_tile * PQ2_0_BLOCK_BYTES;
    let mut tiles = Vec::new();
    tiles
        .try_reserve_exact(expected / tile_bytes)
        .map_err(|_| SaltV2PackageError::AllocationFailed)?;
    for (tile_index, tile) in payload.chunks_exact(tile_bytes).enumerate() {
        let mut trits = Vec::with_capacity(SALT_V2_ALLOCATION_TILE_SIZE);
        let mut scales = Vec::with_capacity(groups_per_tile);
        for (slot, block) in tile.as_chunks::<PQ2_0_BLOCK_BYTES>().0.iter().enumerate() {
            let group = tile_index * groups_per_tile + slot;
            let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]]));
            if !scale.is_finite() {
                return Err(Pq2SaltV2Error::NonFiniteScale { group });
            }
            let magnitude = f16::from_bits(scale.to_bits() & 0x7fff);
            let negate = scale.is_sign_negative();
            let zero = magnitude == f16::ZERO;
            for j in 0..PQ2_0_GROUP_SIZE {
                let code = (block[2 + j / 4] >> ((j % 4) * 2)) & 3;
                if code == 3 {
                    return Err(Pq2SaltV2Error::CodeOutOfRange {
                        index: group * PQ2_0_GROUP_SIZE + j,
                    });
                }
                let trit = code as i8 - 1;
                trits.push(if zero {
                    0
                } else if negate {
                    -trit
                } else {
                    trit
                });
            }
            scales.push(magnitude);
        }
        tiles.push(SaltV2Tile::new(vec![SaltV2Plane::new(trits, scales)?])?);
    }
    Ok(SaltV2Tensor::new(
        name,
        vec![rows as u64, columns as u64],
        tiles,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PrismML's reference decoder (`dequantize_row_pq2_0`), transcribed.
    fn prism_dequantize(payload: &[u8]) -> Vec<f32> {
        payload
            .as_chunks::<PQ2_0_BLOCK_BYTES>()
            .0
            .iter()
            .flat_map(|block| {
                let d = f32::from(f16::from_bits(u16::from_le_bytes([block[0], block[1]])));
                (0..PQ2_0_GROUP_SIZE).map(move |j| {
                    let q = (block[2 + j / 4] >> ((j % 4) * 2)) & 3;
                    (f32::from(q) - 1.0) * d
                })
            })
            .collect()
    }

    fn salt_dequantize(tensor: &SaltV2Tensor) -> Vec<f32> {
        tensor
            .tiles()
            .iter()
            .flat_map(|tile| {
                let plane = &tile.planes()[0];
                plane
                    .trits()
                    .iter()
                    .enumerate()
                    .map(|(i, trit)| {
                        trit.to_f32() * f32::from(plane.scales()[i / PQ2_0_GROUP_SIZE])
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// A `rows x columns` payload whose codes cycle 0, 1, 2 and whose group
    /// scales come from `scale`.
    fn payload(rows: usize, columns: usize, scale: impl Fn(usize) -> f16) -> Vec<u8> {
        let groups = rows * columns / PQ2_0_GROUP_SIZE;
        let mut out = vec![0u8; groups * PQ2_0_BLOCK_BYTES];
        for (group, block) in out
            .as_chunks_mut::<PQ2_0_BLOCK_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            block[..2].copy_from_slice(&scale(group).to_bits().to_le_bytes());
            for (i, byte) in block[2..].iter_mut().enumerate() {
                *byte = (0..4).fold(0u8, |acc, slot| {
                    acc | ((((group + i * 4 + slot) % 3) as u8) << (2 * slot))
                });
            }
        }
        out
    }

    fn assert_same_weights(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (index, (got, want)) in got.iter().zip(want).enumerate() {
            // The canonical rewrites may turn -0.0 into +0.0 and nothing else.
            assert!(
                got.to_bits() == want.to_bits() || (*got == 0.0 && *want == 0.0),
                "weight {index}: {got} != {want}"
            );
        }
    }

    #[test]
    fn every_weight_survives_the_transcode() {
        let bytes = payload(3, 512, |group| f16::from_f32(0.01 + group as f32 * 0.003));
        let tensor = pq2_0_to_salt_v2_tensor("w", 3, 512, &bytes).unwrap();
        assert_eq!(tensor.dims(), &[3, 512]);
        assert_eq!(tensor.tiles().len(), 6);
        assert!(tensor.tiles().iter().all(|tile| tile.planes().len() == 1));
        assert_same_weights(&salt_dequantize(&tensor), &prism_dequantize(&bytes));
    }

    #[test]
    fn the_two_halves_of_a_tile_keep_their_own_scales() {
        let bytes = payload(1, 256, |group| f16::from_f32([0.5, 0.125][group]));
        let tensor = pq2_0_to_salt_v2_tensor("w", 1, 256, &bytes).unwrap();
        let plane = &tensor.tiles()[0].planes()[0];
        assert_eq!(plane.scales(), &[f16::from_f32(0.5), f16::from_f32(0.125)]);
        assert_same_weights(&salt_dequantize(&tensor), &prism_dequantize(&bytes));
    }

    #[test]
    fn negative_and_zero_scales_are_made_canonical_without_changing_a_weight() {
        let scales = [
            f16::from_f32(-0.25),
            f16::from_bits(0x8000),
            f16::ZERO,
            f16::from_f32(0.75),
        ];
        let bytes = payload(2, 256, |group| scales[group]);
        let tensor = pq2_0_to_salt_v2_tensor("w", 2, 256, &bytes).unwrap();
        let stored: Vec<_> = tensor
            .tiles()
            .iter()
            .flat_map(|tile| tile.planes()[0].scales().to_vec())
            .collect();
        assert_eq!(
            stored,
            [
                f16::from_f32(0.25),
                f16::ZERO,
                f16::ZERO,
                f16::from_f32(0.75)
            ]
        );
        assert!(stored.iter().all(|scale| scale.is_sign_positive()));
        assert_same_weights(&salt_dequantize(&tensor), &prism_dequantize(&bytes));
    }

    #[test]
    fn malformed_input_is_refused() {
        let bytes = payload(1, 256, |_| f16::ONE);
        assert_eq!(
            pq2_0_to_salt_v2_tensor("w", 1, 384, &bytes).unwrap_err(),
            Pq2SaltV2Error::ColumnsNotTileAligned { columns: 384 }
        );
        assert_eq!(
            pq2_0_to_salt_v2_tensor("w", 0, 256, &[]).unwrap_err(),
            Pq2SaltV2Error::WrongPayloadLen {
                expected: 0,
                got: 0
            }
        );
        assert_eq!(
            pq2_0_to_salt_v2_tensor("w", 2, 256, &bytes).unwrap_err(),
            Pq2SaltV2Error::WrongPayloadLen {
                expected: 4 * PQ2_0_BLOCK_BYTES,
                got: 2 * PQ2_0_BLOCK_BYTES
            }
        );
        let mut plus_two = bytes.clone();
        plus_two[PQ2_0_BLOCK_BYTES + 2] |= 0b11 << 2;
        assert_eq!(
            pq2_0_to_salt_v2_tensor("w", 1, 256, &plus_two).unwrap_err(),
            Pq2SaltV2Error::CodeOutOfRange { index: 129 }
        );
        let mut infinite = bytes;
        infinite[..2].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
        assert_eq!(
            pq2_0_to_salt_v2_tensor("w", 1, 256, &infinite).unwrap_err(),
            Pq2SaltV2Error::NonFiniteScale { group: 0 }
        );
    }
}
