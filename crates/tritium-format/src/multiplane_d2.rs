//! Multi-plane D2 ternary tensors (the Qwen4 PTQ checkpoint layout) and their
//! conversion to the resident SALT V2 B3 indexed-runtime layout.
//!
//! **Source layout.** A `[rows, cols]` weight with `P` additive planes is stored
//! as `trits_d2 [P, rows, cols / 4]` (code = trit + 1, four codes per byte, least
//! significant pair first) and `scales [P, rows, cols / 128]` (f16, one per
//! 128-column group). The weight is `w = sum_p scales[p] * trits[p]`, accumulated
//! in f32 in plane order ([`dequantize_d2_planes`]).
//!
//! **Resident layout.** Row-major 256-column allocation tiles, each carrying all
//! `P` planes in order: per plane 52 B3 bytes (five trits per byte, base-3 digit
//! `trit + 1`, least significant first; the last byte's four padding digits are
//! zero trits) and two f16 scales (the tile's two 128-groups). This is exactly
//! what `upload_salt_v2` builds from a `SaltV2Tensor` whose tiles each have `P`
//! planes, without materializing one: [`pack_d2_planes_b3_into`].
//!
//! SALT V2 scales are non-negative magnitudes. A negative source scale is folded
//! into its group's trits (negated), and a zero scale zeroes its group's trits;
//! both leave `scale * trit` unchanged.

use half::f16;

/// Columns per allocation tile.
pub const MULTIPLANE_TILE: usize = 256;
/// Columns per scale group.
pub const MULTIPLANE_GROUP: usize = 128;
/// B3 bytes holding one plane of one tile.
pub const MULTIPLANE_B3_TILE_BYTES: usize = 52;

/// A malformed multi-plane D2 tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MultiplaneD2Error {
    /// Columns are zero or not a whole number of 256-column tiles.
    ColumnsNotTileAligned {
        /// The column count.
        cols: usize,
    },
    /// A plane count outside `1..=3`.
    PlaneCount {
        /// The plane count.
        planes: usize,
    },
    /// A buffer of the wrong length.
    Length {
        /// What the buffer holds.
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// A D2 code of 3, which encodes no trit.
    Code {
        /// Plane of the bad code.
        plane: usize,
        /// Flat element index within the plane.
        index: usize,
    },
    /// A non-finite scale.
    Scale {
        /// Plane of the bad scale.
        plane: usize,
        /// Flat group index within the plane.
        group: usize,
    },
}

impl core::fmt::Display for MultiplaneD2Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ColumnsNotTileAligned { cols } => {
                write!(
                    f,
                    "{cols} columns are not a whole number of 256-column tiles"
                )
            }
            Self::PlaneCount { planes } => write!(f, "{planes} planes, expected 1..=3"),
            Self::Length {
                what,
                expected,
                got,
            } => write!(f, "{what} has {got} elements, expected {expected}"),
            Self::Code { plane, index } => {
                write!(f, "plane {plane} element {index} has D2 code 3")
            }
            Self::Scale { plane, group } => {
                write!(f, "plane {plane} group {group} has a non-finite scale")
            }
        }
    }
}

impl std::error::Error for MultiplaneD2Error {}

/// Geometry of one multi-plane D2 tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiplaneD2Shape {
    /// Additive planes, `1..=3`.
    pub planes: usize,
    /// Output rows.
    pub rows: usize,
    /// Input columns, a multiple of 256.
    pub cols: usize,
}

impl MultiplaneD2Shape {
    /// Validate a shape.
    ///
    /// # Errors
    /// Rejects a plane count outside `1..=3` or columns that are not whole tiles.
    pub fn new(planes: usize, rows: usize, cols: usize) -> Result<Self, MultiplaneD2Error> {
        if !(1..=3).contains(&planes) {
            return Err(MultiplaneD2Error::PlaneCount { planes });
        }
        if cols == 0 || !cols.is_multiple_of(MULTIPLANE_TILE) {
            return Err(MultiplaneD2Error::ColumnsNotTileAligned { cols });
        }
        Ok(Self { planes, rows, cols })
    }

    /// D2 bytes per plane row.
    #[must_use]
    pub const fn d2_row_bytes(self) -> usize {
        self.cols / 4
    }

    /// Scale groups per row.
    #[must_use]
    pub const fn groups_per_row(self) -> usize {
        self.cols / MULTIPLANE_GROUP
    }

    /// Allocation tiles per row.
    #[must_use]
    pub const fn tiles_per_row(self) -> usize {
        self.cols / MULTIPLANE_TILE
    }

    /// Length of the whole `trits_d2` buffer.
    #[must_use]
    pub const fn d2_len(self) -> usize {
        self.planes * self.rows * self.d2_row_bytes()
    }

    /// Length of the whole `scales` buffer.
    #[must_use]
    pub const fn scales_len(self) -> usize {
        self.planes * self.rows * self.groups_per_row()
    }

    /// Resident B3 payload bytes for `rows` rows.
    #[must_use]
    pub const fn b3_payload_len(self, rows: usize) -> usize {
        rows * self.tiles_per_row() * self.planes * MULTIPLANE_B3_TILE_BYTES
    }

    /// Resident scale entries (f16) for `rows` rows.
    #[must_use]
    pub const fn b3_scales_len(self, rows: usize) -> usize {
        rows * self.tiles_per_row() * self.planes * 2
    }

    fn check(self, trits_d2: &[u8], scales: &[u16]) -> Result<(), MultiplaneD2Error> {
        if trits_d2.len() != self.d2_len() {
            return Err(MultiplaneD2Error::Length {
                what: "trits_d2",
                expected: self.d2_len(),
                got: trits_d2.len(),
            });
        }
        if scales.len() != self.scales_len() {
            return Err(MultiplaneD2Error::Length {
                what: "scales",
                expected: self.scales_len(),
                got: scales.len(),
            });
        }
        Ok(())
    }
}

/// The trit of D2 `code`, or `None` for the invalid code 3.
const fn d2_trit(code: u8) -> Option<i8> {
    match code {
        0 => Some(-1),
        1 => Some(0),
        2 => Some(1),
        _ => None,
    }
}

// A B3 byte represents five digits. A 10-bit slice of little-endian
// D2 holds those same digits. The caller checks every code before using
// this table, including codes under signed or zero scales.
const B3: [u8; 1024] = {
    let mut table = [0; 1024];
    let mut i = 0;
    while i < table.len() {
        let mut digit = 5;
        let mut out = 0;
        while digit != 0 {
            digit -= 1;
            out = out * 3 + ((i >> (digit * 2)) & 3);
        }
        table[i] = out as u8;
        i += 1;
    }
    table
};

fn normalize_group(src: &[u8], dst: &mut [u8], bits: u16) -> Result<(), usize> {
    for (i, (input, output)) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
        .enumerate()
    {
        let packed = u64::from_le_bytes(*input);
        let invalid = packed & (packed >> 1) & 0x5555_5555_5555_5555;
        if invalid != 0 {
            return Err(i * 32 + invalid.trailing_zeros() as usize / 2);
        }
        // Valid pairs never exceed 2, so the subtraction cannot borrow
        // from the next pair. This also covers negative subnormal scales.
        let normalized = if bits & 0x7fff == 0 {
            0x5555_5555_5555_5555
        } else if bits & 0x8000 != 0 {
            0xaaaa_aaaa_aaaa_aaaa - packed
        } else {
            packed
        };
        *output = normalized.to_le_bytes();
    }
    Ok(())
}

fn transcode_tile(input: &[u8; 65], output: &mut [u8; MULTIPLANE_B3_TILE_BYTES]) {
    for (src, dst) in input
        .as_chunks::<5>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<4>().0)
    {
        let bits =
            u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as u64 | (u64::from(src[4]) << 32);
        *dst = [
            B3[(bits & 1023) as usize],
            B3[(bits >> 10 & 1023) as usize],
            B3[(bits >> 20 & 1023) as usize],
            B3[(bits >> 30) as usize],
        ];
    }
}

/// Pack rows `first_row..first_row + rows` of a multi-plane D2 tensor into the
/// resident B3 layout, writing exactly [`MultiplaneD2Shape::b3_payload_len`]`(rows)`
/// payload bytes and [`MultiplaneD2Shape::b3_scales_len`]`(rows)` scale bits.
///
/// Row ranges pack independently and concatenate, so a caller may split a large
/// tensor across threads, or stack several tensors of one width and plane count
/// into one resident tensor.
///
/// # Errors
/// Rejects wrong buffer lengths, a row range past the tensor, a D2 code of 3, or
/// a non-finite scale.
pub fn pack_d2_planes_b3_into(
    shape: MultiplaneD2Shape,
    trits_d2: &[u8],
    scales: &[u16],
    first_row: usize,
    rows: usize,
    payload: &mut [u8],
    scale_out: &mut [u16],
) -> Result<(), MultiplaneD2Error> {
    shape.check(trits_d2, scales)?;
    let end = first_row
        .checked_add(rows)
        .filter(|&end| end <= shape.rows)
        .ok_or(MultiplaneD2Error::Length {
            what: "row range",
            expected: shape.rows,
            got: first_row.saturating_add(rows),
        })?;
    if payload.len() != shape.b3_payload_len(rows) {
        return Err(MultiplaneD2Error::Length {
            what: "B3 payload",
            expected: shape.b3_payload_len(rows),
            got: payload.len(),
        });
    }
    if scale_out.len() != shape.b3_scales_len(rows) {
        return Err(MultiplaneD2Error::Length {
            what: "B3 scales",
            expected: shape.b3_scales_len(rows),
            got: scale_out.len(),
        });
    }
    let row_bytes = shape.d2_row_bytes();
    let groups = shape.groups_per_row();
    let plane_d2 = shape.rows * row_bytes;
    let plane_scales = shape.rows * groups;
    let mut payload_chunks = payload
        .as_chunks_mut::<MULTIPLANE_B3_TILE_BYTES>()
        .0
        .iter_mut();
    let mut scale_chunks = scale_out.as_chunks_mut::<2>().0.iter_mut();
    // One extra D2 byte supplies four neutral digits in the final B3 byte.
    let mut normalized = [0x55; 65];
    for row in first_row..end {
        for tile in 0..shape.tiles_per_row() {
            for plane in 0..shape.planes {
                let tile_bytes = &trits_d2[plane * plane_d2 + row * row_bytes + tile * 64..][..64];
                let out_scales = scale_chunks.next().ok_or(MultiplaneD2Error::Length {
                    what: "B3 scales",
                    expected: 0,
                    got: 0,
                })?;
                for (half, out_scale) in out_scales.iter_mut().enumerate() {
                    let group = row * groups + tile * 2 + half;
                    let bits = scales[plane * plane_scales + group];
                    let scale = f16::from_bits(bits);
                    if !scale.is_finite() {
                        return Err(MultiplaneD2Error::Scale { plane, group });
                    }
                    *out_scale = bits & 0x7fff;
                    let start = half * 32;
                    normalize_group(
                        &tile_bytes[start..start + 32],
                        &mut normalized[start..start + 32],
                        bits,
                    )
                    .map_err(|column| MultiplaneD2Error::Code {
                        plane,
                        index: group * MULTIPLANE_GROUP + column,
                    })?;
                }
                let out = payload_chunks.next().ok_or(MultiplaneD2Error::Length {
                    what: "B3 payload",
                    expected: 0,
                    got: 0,
                })?;
                transcode_tile(&normalized, out);
            }
        }
    }
    Ok(())
}

/// Dense f32 weights `[rows, cols]` of a multi-plane D2 tensor:
/// `w = sum_p scales[p] * trits[p]`, accumulated in f32 in plane order.
///
/// # Errors
/// Rejects wrong buffer lengths or a D2 code of 3.
pub fn dequantize_d2_planes(
    shape: MultiplaneD2Shape,
    trits_d2: &[u8],
    scales: &[u16],
) -> Result<Vec<f32>, MultiplaneD2Error> {
    shape.check(trits_d2, scales)?;
    let per_plane = shape.rows * shape.cols;
    let mut out = vec![0.0f32; per_plane];
    for plane in 0..shape.planes {
        let codes = &trits_d2[plane * shape.rows * shape.d2_row_bytes()..];
        let plane_scales = &scales[plane * shape.rows * shape.groups_per_row()..];
        for (index, value) in out.iter_mut().enumerate() {
            let code = (codes[index / 4] >> ((index % 4) * 2)) & 3;
            let trit = d2_trit(code).ok_or(MultiplaneD2Error::Code { plane, index })?;
            let row = index / shape.cols;
            let group = row * shape.groups_per_row() + (index % shape.cols) / MULTIPLANE_GROUP;
            let scale = f16::from_bits(plane_scales[group]).to_f32();
            *value += scale * f32::from(trit);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::salt_v2::SaltV2Codec;
    use crate::salt_v2_package::{SaltV2Plane, SaltV2Tensor, SaltV2Tile, pack_salt_v2_plane};

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    #[test]
    fn b3_packing_matches_the_package_tensor_and_dequantization() {
        let shape = MultiplaneD2Shape::new(2, 3, 512).unwrap();
        let mut state = 7u64;
        let trits: Vec<u8> = (0..shape.d2_len())
            .map(|_| {
                let mut byte = 0u8;
                for pair in 0..4 {
                    byte |= ((lcg(&mut state) % 3) as u8) << (pair * 2);
                }
                byte
            })
            .collect();
        let mut scales: Vec<u16> = (0..shape.scales_len())
            .map(|_| f16::from_f32((lcg(&mut state) % 1000) as f32 / 4096.0 + 0.01).to_bits())
            .collect();
        scales[1] |= 0x8000; // a negative scale
        scales[2] = 0x8000; // negative zero
        scales[5] = 0; // zero
        let mut payload = vec![0u8; shape.b3_payload_len(3)];
        let mut packed_scales = vec![0u16; shape.b3_scales_len(3)];
        pack_d2_planes_b3_into(
            shape,
            &trits,
            &scales,
            0,
            3,
            &mut payload,
            &mut packed_scales,
        )
        .unwrap();

        // The same weights as SALT V2 tiles: dequantize, then rebuild every plane
        // from the original codes with the sign folding the packer applies.
        let dense = dequantize_d2_planes(shape, &trits, &scales).unwrap();
        let mut tiles = Vec::new();
        for row in 0..3 {
            for tile in 0..2 {
                let mut planes = Vec::new();
                for plane in 0..2 {
                    let mut raw = Vec::new();
                    let mut tile_scales = Vec::new();
                    for half in 0..2 {
                        let group = row * 4 + tile * 2 + half;
                        let bits = scales[plane * 12 + group];
                        let magnitude = bits & 0x7fff;
                        tile_scales.push(f16::from_bits(magnitude));
                        for column in 0..128 {
                            let index = row * 512 + tile * 256 + half * 128 + column;
                            let code =
                                (trits[plane * 3 * 128 + index / 4] >> ((index % 4) * 2)) & 3;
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
        let tensor = SaltV2Tensor::new("t", vec![3, 512], tiles).unwrap();
        let mut expected_payload = Vec::new();
        let mut expected_scales = Vec::new();
        let mut rebuilt = vec![0.0f32; 3 * 512];
        for (tile_index, tile) in tensor.tiles().iter().enumerate() {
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
        assert_eq!(payload, expected_payload);
        assert_eq!(packed_scales, expected_scales);
        assert_eq!(rebuilt, dense);

        // Row ranges pack independently and concatenate.
        let mut tail = vec![0u8; shape.b3_payload_len(2)];
        let mut tail_scales = vec![0u16; shape.b3_scales_len(2)];
        pack_d2_planes_b3_into(shape, &trits, &scales, 1, 2, &mut tail, &mut tail_scales).unwrap();
        assert_eq!(tail, payload[shape.b3_payload_len(1)..]);
        assert_eq!(tail_scales, packed_scales[shape.b3_scales_len(1)..]);
    }

    #[test]
    fn every_d2_code_and_signed_scale_matches_scalar_packing() {
        let shape = MultiplaneD2Shape::new(1, 1, 256).unwrap();
        for half in 0..2 {
            for bits in [
                0x0000, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
            ] {
                for byte in 0..=255u8 {
                    let mut d2 = [0x55; 64];
                    d2[half * 32..half * 32 + 32].fill(byte);
                    let mut scales = [0x3c00; 2];
                    scales[half] = bits;
                    let mut payload = [0xff; 52];
                    let mut actual = [0u16; 2];
                    let result = pack_d2_planes_b3_into(
                        shape,
                        &d2,
                        &scales,
                        0,
                        1,
                        &mut payload,
                        &mut actual,
                    );
                    if let Some(first) = (0..4).find(|&i| byte >> (i * 2) & 3 == 3) {
                        assert_eq!(
                            result,
                            Err(MultiplaneD2Error::Code {
                                plane: 0,
                                index: half * 128 + first
                            })
                        );
                        continue;
                    }
                    result.unwrap();
                    assert_eq!(actual, scales.map(|v| v & 0x7fff));
                    for col in 0..260 {
                        let expected = if col / 128 != half || bits & 0x7fff == 0 {
                            1
                        } else {
                            let digit = byte >> (col % 4 * 2) & 3;
                            if bits & 0x8000 == 0 { digit } else { 2 - digit }
                        };
                        let got = payload[col / 5] / 3u8.pow((col % 5) as u32) % 3;
                        assert_eq!(got, expected, "{half} {bits} {col} {byte}");
                    }
                }
            }
        }
    }

    #[test]
    fn malformed_codes_report_original_plane_and_column_including_zero_scales() {
        let shape = MultiplaneD2Shape::new(3, 3, 512).unwrap();
        let mut bytes = vec![0x55; shape.d2_len()];
        let scales = vec![0x8000; shape.scales_len()];
        let mut payload = vec![0; shape.b3_payload_len(1)];
        let mut out = vec![0; shape.b3_scales_len(1)];
        for col in 0..shape.cols {
            let i = (2 * shape.rows + 1) * shape.d2_row_bytes() + col / 4;
            bytes[i] |= 3 << (col % 4 * 2);
            let result =
                pack_d2_planes_b3_into(shape, &bytes, &scales, 1, 1, &mut payload, &mut out);
            assert_eq!(
                result,
                Err(MultiplaneD2Error::Code {
                    plane: 2,
                    index: shape.cols + col
                })
            );
            bytes[i] = 0x55;
        }
    }

    #[test]
    fn tile_map_matches_naive_base_three_on_mixed_planes() {
        for planes in 1..=3 {
            let s = MultiplaneD2Shape::new(planes, 17, 2048).unwrap();
            let mut state = 123;
            let bytes: Vec<_> = (0..s.d2_len())
                .map(|_| (0..4).fold(0u8, |v, _| v << 2 | (lcg(&mut state) % 3) as u8))
                .collect();
            let scales: Vec<_> = (0..s.scales_len())
                .map(|i| [0, 0x3c00, 0x8001, 0xbc00, 1, 0x8000][i % 6])
                .collect();
            let mut payload = vec![0; s.b3_payload_len(s.rows)];
            let mut out = vec![0; s.b3_scales_len(s.rows)];
            pack_d2_planes_b3_into(s, &bytes, &scales, 0, s.rows, &mut payload, &mut out).unwrap();
            for (i, tile) in payload.as_chunks::<52>().0.iter().enumerate() {
                let src = i % planes * s.rows * s.tiles_per_row() + i / planes;
                let mut expected = [0u8; 52];
                for col in 0..260 {
                    let digit = if col >= 256 {
                        1
                    } else {
                        let v = bytes[src * 64 + col / 4] >> (col % 4 * 2) & 3;
                        let scale = scales[2 * src + col / 128];
                        assert_eq!(out[i * 2 + col / 128], scale & 0x7fff);
                        if scale & 0x7fff == 0 {
                            1
                        } else if scale & 0x8000 != 0 {
                            2 - v
                        } else {
                            v
                        }
                    };
                    expected[col / 5] += digit * 3u8.pow((col % 5) as u32);
                }
                assert_eq!(*tile, expected);
            }
        }
    }

    #[test]
    fn rejects_bad_codes_and_shapes() {
        assert!(MultiplaneD2Shape::new(4, 1, 256).is_err());
        assert!(MultiplaneD2Shape::new(1, 1, 128).is_err());
        let shape = MultiplaneD2Shape::new(1, 1, 256).unwrap();
        let mut trits = vec![0x55u8; 64];
        trits[3] = 0xff;
        let scales = vec![f16::ONE.to_bits(); 2];
        let mut payload = vec![0u8; 52];
        let mut out = vec![0u16; 2];
        assert!(matches!(
            pack_d2_planes_b3_into(shape, &trits, &scales, 0, 1, &mut payload, &mut out),
            Err(MultiplaneD2Error::Code { plane: 0, .. })
        ));
        assert!(dequantize_d2_planes(shape, &trits, &scales).is_err());
    }
}
