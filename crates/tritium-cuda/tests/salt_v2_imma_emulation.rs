//! Independent arithmetic checks for the small-batch SALT V2 GEMMs.
//!
//! The prepared fragment test emulates the Rust kernel's signed trits,
//! natural column order, three-limb packing and FP32 accumulation, and
//! compares them with scalar group dots. The earlier v1 and v2 checks
//! below preserve the historical permutation, unsigned digits, row sums,
//! and fused scaling as independent arithmetic controls. Their private
//! scratch layouts differ from those of the Rust kernels.
//!
//! The historical controls agree bit for bit at each m from 1 to 16
//! and test the need for all three limbs. The integration tests in
//! salt_v2_stream.rs compare both compiled integer kernels on CUDA.

// The emulation indexes lanes, rows, limbs and k slots the way the kernels do,
// so its loops say which index they walk instead of zipping iterators.
#![allow(clippy::needless_range_loop)]

use half::f16;
use tritium_format::salt_v2::pack_b3;
use tritium_format::salt_v2_package::{SaltV2Plane, SaltV2Tensor, SaltV2Tile, SaltV2Transform};

const TILE: usize = 256;
const SCALE_GROUP: usize = 128;

// ---------------------------------------------------------------------------
// CUDA intrinsics.

fn umulhi(a: u32, b: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) >> 32) as u32
}

/// `__byte_perm(x, y, s)`: byte n of the result is byte `s<4n+2:4n>` of `{y, x}`.
/// The kernels never set a selector nibble's top bit (sign replication).
fn byte_perm(x: u32, y: u32, s: u32) -> u32 {
    let bytes = u64::from(x) | (u64::from(y) << 32);
    (0..4).fold(0u32, |out, n| {
        let nibble = (s >> (4 * n)) & 0xF;
        assert!(nibble < 8, "selector {s:#x} uses sign replication");
        out | ((((bytes >> (8 * nibble)) & 0xFF) as u32) << (8 * n))
    })
}

/// `__funnelshift_r(lo, hi, shift)`.
fn funnelshift_r(lo: u32, hi: u32, shift: u32) -> u32 {
    (((u64::from(hi) << 32) | u64::from(lo)) >> (shift & 31)) as u32
}

// ---------------------------------------------------------------------------
// Base-3 digit decode (`salt_imma::digits2`, `digits_word`, `digits_tail`).

/// Two B3 bytes in the 16-bit lanes of `x` to (digits 0-3 of the low lane's
/// byte, of the high lane's byte, digit 4 of each lane at bits 0-1 and 16-17).
fn digits2(x: u32) -> (u32, u32, u32) {
    let q1 = umulhi(x, 171 << 23) & 0x007F_007F;
    let q2 = umulhi(x, 57 << 23) & 0x001F_001F;
    let q3 = umulhi(x, 19 << 23) & 0x000F_000F;
    let q4 = umulhi(x, 203 << 18) & 0x0003_0003;
    let d01 = x
        .wrapping_add(253u32.wrapping_mul(q1))
        .wrapping_sub(768u32.wrapping_mul(q2));
    let d23 = q2
        .wrapping_add(253u32.wrapping_mul(q3))
        .wrapping_sub(768u32.wrapping_mul(q4));
    (byte_perm(d01, d23, 0x5410), byte_perm(d01, d23, 0x7632), q4)
}

/// Digits 0-3 of each byte of `w` (one register per byte) and digit 4 of byte
/// i in byte i of the fifth.
fn digits_word(w: u32) -> ([u32; 4], u32) {
    let (r0, r2, top_even) = digits2(w & 0x00FF_00FF);
    let (r1, r3, top_odd) = digits2((w >> 8) & 0x00FF_00FF);
    ([r0, r1, r2, r3], top_even | (top_odd << 8))
}

/// Lane c's tail register: trits 4c .. 4c + 3 of word 12.
fn digits_tail(w: u32, c: u32) -> u32 {
    let first = (4 * c) / 5;
    let skip = (4 * c) % 5;
    let pair = ((w >> (8 * first)) & 0xFF) | (((w >> (8 * first + 8)) & 0xFF) << 16);
    let (lo, hi, top) = digits2(pair);
    let upper = byte_perm(top, hi, 0x6540);
    if skip == 4 {
        upper
    } else {
        funnelshift_r(lo, upper, 8 * skip)
    }
}

fn base3_digits(byte: u32) -> [u32; 5] {
    let mut rest = byte;
    [0; 5].map(|_| {
        let digit = rest % 3;
        rest /= 3;
        digit
    })
}

// ---------------------------------------------------------------------------
// The weights, as the kernels see them.

/// A plane-tile: its 13 B3 payload words and its two group scales.
#[derive(Clone)]
struct PlaneTile {
    words: [u32; 13],
    scales: [f32; 2],
}

struct Weights {
    rows: usize,
    columns: usize,
    /// `[row * tiles_per_row + tile]`: the tile's plane-tiles, in plane order.
    tiles: Vec<Vec<PlaneTile>>,
    /// The same weights in f64, row-major.
    dense: Vec<f64>,
}

impl Weights {
    fn tiles_per_row(&self) -> usize {
        self.columns / TILE
    }

    fn tile(&self, row: usize, tile: usize) -> &[PlaneTile] {
        &self.tiles[row * self.tiles_per_row() + tile]
    }
}

/// Deterministic trits with every value present and one zero per four, as in
/// `salt_v2_stream.rs`.
fn trits_for(tile: usize, plane: usize) -> Vec<i8> {
    let zero_slot = (tile + plane) % 4;
    (0..TILE)
        .map(|index| {
            if index % 4 == zero_slot {
                0
            } else if (index * 7 + tile * 3 + plane) % 5 < 2 {
                1
            } else {
                -1
            }
        })
        .collect()
}

/// A SALT V2 tensor built like `salt_v2_stream.rs`'s, then read back the way
/// the resident upload lays it out: plane-tiles in row-major tile order, each
/// `pack_b3` of its trits.
fn weights(rows: usize, columns: usize, planes_of: impl Fn(usize) -> usize) -> Weights {
    let tiles: Vec<SaltV2Tile> = (0..rows * columns / TILE)
        .map(|tile| {
            let planes = (0..planes_of(tile))
                .map(|plane| {
                    let scales = (0..TILE / SCALE_GROUP)
                        .map(|group| {
                            let step = (tile * 5 + group * 3 + plane) % 17;
                            f16::from_f32(0.03125 + step as f32 / 64.0)
                        })
                        .collect();
                    SaltV2Plane::new_with_scale_group_size(
                        trits_for(tile, plane),
                        scales,
                        SCALE_GROUP,
                    )
                    .unwrap()
                })
                .collect();
            SaltV2Tile::new(planes).unwrap()
        })
        .collect();
    let tensor = SaltV2Tensor::new_with_layout(
        "emulated.weight",
        vec![rows as u64, columns as u64],
        SaltV2Transform::None,
        SCALE_GROUP,
        tiles,
    )
    .unwrap();
    let tiles_per_row = columns / TILE;
    let mut dense = vec![0.0f64; rows * columns];
    let tiles = tensor
        .tiles()
        .iter()
        .enumerate()
        .map(|(index, tile)| {
            let (row, t) = (index / tiles_per_row, index % tiles_per_row);
            tile.planes()
                .iter()
                .map(|plane| {
                    let bytes = pack_b3(plane.trits()).unwrap();
                    assert_eq!(bytes.len(), 52);
                    let mut words = [0u32; 13];
                    for (word, chunk) in words.iter_mut().zip(bytes.chunks(4)) {
                        *word = u32::from_le_bytes(chunk.try_into().unwrap());
                    }
                    let scales = [plane.scales()[0].to_f32(), plane.scales()[1].to_f32()];
                    for (index, trit) in plane.trits().iter().enumerate() {
                        dense[row * columns + t * TILE + index] +=
                            f64::from(scales[index / SCALE_GROUP]) * f64::from(trit.get());
                    }
                    PlaneTile { words, scales }
                })
                .collect()
        })
        .collect();
    Weights {
        rows,
        columns,
        tiles,
        dense,
    }
}

fn smooth_activation(batch: usize, columns: usize) -> Vec<f32> {
    (0..batch * columns)
        .map(|index| ((index as f32) * 0.37).sin() * 0.8 + ((index % 13) as f32 - 6.0) / 50.0)
        .collect()
}

/// A wide spread inside each 128-column group: mostly O(1), some near zero,
/// one outlier of about 100 per group (`salt_v2_stream.rs`'s spiky input).
fn spiky_activation(batch: usize, columns: usize) -> Vec<f32> {
    (0..batch * columns)
        .map(|index| {
            let base = ((index as f32) * 0.37).sin() * 0.8;
            match index % 128 {
                17 => base * 120.0 + 3.0,
                40..=47 => base * 1e-4,
                _ => base + ((index % 13) as f32 - 6.0) / 50.0,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Shared arithmetic: activation quantization and limbs.

/// One 128-column group of one activation row, quantized as both kernels do
/// (v1 `salt_imma::quantize`, v2 `salt_v2_imma2_split_act`).
struct Group {
    values: [i32; SCALE_GROUP],
    sum: i32,
    down: f32,
}

fn quantize_group(x: &[f32]) -> Group {
    let peak = x
        .iter()
        .fold(0u32, |peak, v| peak.max(v.to_bits() & 0x7FFF_FFFF));
    let e = (148 - (peak >> 23) as i32).min(126);
    let up = f32::from_bits(((127 + e) << 23) as u32);
    let down = if peak < 0x7F80_0000 {
        f32::from_bits(((127 - e) << 23) as u32)
    } else {
        f32::from_bits(0x7FC0_0000)
    };
    let mut values = [0i32; SCALE_GROUP];
    let mut sum = 0i32;
    for (value, &v) in values.iter_mut().zip(x) {
        *value = (v.mul_add(up, 12_582_912.0).to_bits() as i32).wrapping_sub(0x4B40_0000);
        sum = sum.wrapping_add(*value);
    }
    Group { values, sum, down }
}

/// An activation row of one tile: both groups.
struct TileRow {
    values: [i32; TILE],
    sum: [i32; 2],
    down: [f32; 2],
}

fn quantize_tile_row(x: Option<&[f32]>) -> TileRow {
    let zeros = [0.0f32; TILE];
    let x = x.unwrap_or(&zeros);
    let groups = [
        quantize_group(&x[..SCALE_GROUP]),
        quantize_group(&x[SCALE_GROUP..]),
    ];
    let mut values = [0i32; TILE];
    values[..SCALE_GROUP].copy_from_slice(&groups[0].values);
    values[SCALE_GROUP..].copy_from_slice(&groups[1].values);
    TileRow {
        values,
        sum: [groups[0].sum, groups[1].sum],
        down: [groups[0].down, groups[1].down],
    }
}

/// x = l0 * 2^16 + l1 * 2^8 + l2, every limb a signed byte (`pack`).
fn limbs(x: i32) -> [u8; 3] {
    let mid = x.wrapping_add(128) >> 8;
    let top = mid.wrapping_add(128) >> 8;
    [top as u8, mid as u8, x as u8]
}

/// Four values' limb `l` packed one byte each, value i in byte i.
fn limb_word(values: [i32; 4], l: usize) -> u32 {
    u32::from_le_bytes(values.map(|v| limbs(v)[l]))
}

// ---------------------------------------------------------------------------
// mma.sync.m16n8k32.row.col.s32.s8.s8.s32, per the PTX ISA fragment layouts.

/// A lane's A fragment (a0..a3) and B fragment (b0, b1); lane = 4g + c.
type AFrag = [[u32; 4]; 32];
type BFrag = [[u32; 2]; 32];
type CFrag = [[i32; 4]; 32];

fn mma(acc: &mut CFrag, a: &AFrag, b: &BFrag) {
    let byte = |word: u32, i: usize| i32::from(word.to_le_bytes()[i] as i8);
    let mut am = [[0i32; 32]; 16];
    let mut bm = [[0i32; 32]; 8]; // [n][k]
    for lane in 0..32 {
        let (g, c) = (lane / 4, lane % 4);
        for i in 0..4 {
            am[g][4 * c + i] = byte(a[lane][0], i);
            am[g + 8][4 * c + i] = byte(a[lane][1], i);
            am[g][16 + 4 * c + i] = byte(a[lane][2], i);
            am[g + 8][16 + 4 * c + i] = byte(a[lane][3], i);
            bm[g][4 * c + i] = byte(b[lane][0], i);
            bm[g][16 + 4 * c + i] = byte(b[lane][1], i);
        }
    }
    let dot = |row: usize, col: usize| {
        (0..32).fold(0i32, |sum, k| sum.wrapping_add(am[row][k] * bm[col][k]))
    };
    for lane in 0..32 {
        let (g, c) = (lane / 4, lane % 4);
        let d = &mut acc[lane];
        d[0] = d[0].wrapping_add(dot(g, 2 * c));
        d[1] = d[1].wrapping_add(dot(g, 2 * c + 1));
        d[2] = d[2].wrapping_add(dot(g + 8, 2 * c));
        d[3] = d[3].wrapping_add(dot(g + 8, 2 * c + 1));
    }
}

fn shift8(acc: &mut CFrag) {
    for lane in acc.iter_mut() {
        for value in lane.iter_mut() {
            *value = ((*value as u32) << 8) as i32;
        }
    }
}

// ---------------------------------------------------------------------------
// Launch geometry shared by both kernels.

/// The problem one launch solves: `m` activation rows against `weights`, with
/// `splits` K-splits (tiles split evenly by index).
struct Launch<'a> {
    weights: &'a Weights,
    act: &'a [f32],
    m: usize,
    splits: usize,
}

impl Launch<'_> {
    fn tile_range(&self, split: usize) -> std::ops::Range<usize> {
        let tiles = self.weights.tiles_per_row();
        tiles * split / self.splits..tiles * (split + 1) / self.splits
    }

    fn act_tile(&self, row: usize, tile: usize) -> Option<&[f32]> {
        (row < self.m).then(|| {
            let start = row * self.weights.columns + tile * TILE;
            &self.act[start..start + TILE]
        })
    }

    /// One warp's outputs: `out[lane][n][e]`.
    fn store(&self, warp: usize, split: usize, out: &[Vec<[f32; 4]>], partial: &mut [f32]) {
        let rows = self.weights.rows;
        for (lane, lane_out) in out.iter().enumerate() {
            let (g, c) = (lane / 4, lane % 4);
            for (n, values) in lane_out.iter().enumerate() {
                for (e, &value) in values.iter().enumerate() {
                    let act_row = n * 8 + 2 * c + (e & 1);
                    if act_row >= self.m {
                        continue;
                    }
                    let row = warp * 16 + g + if e < 2 { 0 } else { 8 };
                    partial[(split * self.m + act_row) * rows + row] = value;
                }
            }
        }
    }

    /// `salt_v2_mma_reduce`: sum the partials in split order (or take the only
    /// split as is), `[m, rows]`.
    fn reduce(&self, partial: &[f32]) -> Vec<f32> {
        let len = self.m * self.weights.rows;
        if self.splits == 1 {
            return partial[..len].to_vec();
        }
        (0..len)
            .map(|index| (0..self.splits).fold(0.0f32, |sum, s| sum + partial[s * len + index]))
            .collect()
    }

    fn run(&self, warp_body: impl Fn(&Self, usize, usize) -> Vec<Vec<[f32; 4]>>) -> Vec<f32> {
        assert!((1..=16).contains(&self.m));
        assert_eq!(self.weights.rows % 16, 0);
        let mut partial = vec![0.0f32; self.splits * self.m * self.weights.rows];
        for split in 0..self.splits {
            for warp in 0..self.weights.rows / 16 {
                let out = warp_body(self, warp, split);
                self.store(warp, split, &out, &mut partial);
            }
        }
        self.reduce(&partial)
    }

    /// The most planes any of the warp's sixteen rows has in `tile`.
    fn most(&self, warp: usize, tile: usize) -> usize {
        (0..16)
            .map(|r| self.weights.tile(warp * 16 + r, tile).len())
            .max()
            .unwrap()
    }
}

/// Lane (g, c)'s rows g and g + 8 for plane `p` of `tile`: words c, c + 4,
/// c + 8 and 12 (`missing` where the row has fewer planes) and the scale pairs
/// (zero where it has fewer).
fn lane_plane_words(
    launch: &Launch<'_>,
    warp: usize,
    tile: usize,
    p: usize,
    lane: usize,
    missing: u32,
) -> ([[u32; 4]; 2], [[f32; 2]; 2]) {
    let (g, c) = (lane / 4, lane % 4);
    let mut words = [[missing; 4]; 2];
    let mut scales = [[0.0f32; 2]; 2];
    for r in 0..2 {
        let planes = launch.weights.tile(warp * 16 + g + 8 * r, tile);
        if let Some(plane) = planes.get(p) {
            for j in 0..4 {
                words[r][j] = plane.words[if j < 3 { c + 4 * j } else { 12 }];
            }
            scales[r] = plane.scales;
        }
    }
    (words, scales)
}

/// Both kernels' fold of one n-tile's two group sums into `out`, in their
/// order: element by element, group 0 then group 1.
fn fold(
    out: &mut [f32; 4],
    acc: [&[i32; 4]; 2],
    scales: &[[f32; 2]; 2],
    row_sum: [[i32; 2]; 2],
    row_down: [[f32; 2]; 2],
) {
    for e in 0..4 {
        let w_scale = scales[if e < 2 { 0 } else { 1 }];
        let (sum, down) = (row_sum[e & 1], row_down[e & 1]);
        out[e] = (acc[0][e].wrapping_sub(sum[0]) as f32).mul_add(w_scale[0] * down[0], out[e]);
        out[e] = (acc[1][e].wrapping_sub(sum[1]) as f32).mul_add(w_scale[1] * down[1], out[e]);
    }
}

// ---------------------------------------------------------------------------
// v1: salt_v2_imma_rows16_f32.

/// v1's column of slot `i` of register `reg` on quad lane `c`.
fn v1_column(reg: usize, c: usize, i: usize) -> usize {
    if reg < 12 {
        20 * (c + 4 * (reg >> 2)) + 5 * (reg & 3) + i
    } else if reg < 15 {
        20 * (c + 4 * (reg - 12)) + 5 * i + 4
    } else {
        240 + 4 * c + i
    }
}

fn v1_group0_mask(reg: usize, c: usize) -> u32 {
    (0..4).fold(0u32, |mask, i| {
        if v1_column(reg, c, i) < 128 {
            mask | (0xFF << (8 * i))
        } else {
            mask
        }
    })
}

/// v1's sixteen registers of one row in its order: digits 0-3 of the bytes of
/// words c, c + 4, c + 8 (0-11), their digit-4 registers (12-14), the tail (15).
fn v1_registers(words: &[u32; 4], c: usize) -> [u32; 16] {
    let mut w = [0u32; 16];
    for j in 0..3 {
        let (q, d) = digits_word(words[j]);
        w[4 * j..4 * j + 4].copy_from_slice(&q);
        w[12 + j] = d;
    }
    w[15] = digits_tail(words[3], c as u32);
    w
}

fn v1_warp(launch: &Launch<'_>, warp: usize, split: usize) -> Vec<Vec<[f32; 4]>> {
    let n_tiles = launch.m.div_ceil(8);
    let mut out = vec![vec![[0.0f32; 4]; n_tiles]; 32];
    for tile in launch.tile_range(split) {
        // The block's staging: every staged row quantized, limbs in slot order,
        // read back as each lane's B fragment of each step.
        let staged: Vec<TileRow> = (0..8 * n_tiles)
            .map(|row| quantize_tile_row(launch.act_tile(row, tile)))
            .collect();
        let b_frag = |limb: usize, n: usize, s: usize| -> BFrag {
            std::array::from_fn(|lane| {
                let (g, c) = (lane / 4, lane % 4);
                let row = &staged[n * 8 + g];
                [0, 1].map(|half| {
                    let values = std::array::from_fn(|i| row.values[v1_column(2 * s + half, c, i)]);
                    limb_word(values, limb)
                })
            })
        };
        for p in 0..launch.most(warp, tile) {
            let mut regs = [[[0u32; 16]; 2]; 32];
            let mut scales = [[[0.0f32; 2]; 2]; 32];
            for lane in 0..32 {
                let (words, lane_scales) = lane_plane_words(launch, warp, tile, p, lane, 0);
                for r in 0..2 {
                    let has_plane = launch
                        .weights
                        .tile(warp * 16 + lane / 4 + 8 * r, tile)
                        .len()
                        > p;
                    regs[lane][r] = if has_plane {
                        v1_registers(&words[r], lane % 4)
                    } else {
                        [0x0101_0101; 16]
                    };
                }
                scales[lane] = lane_scales;
            }
            for n in 0..n_tiles {
                let mut acc = [[[0i32; 4]; 32]; 2];
                for limb in 0..3 {
                    if limb > 0 {
                        shift8(&mut acc[0]);
                        shift8(&mut acc[1]);
                    }
                    for s in 0..8 {
                        let b = b_frag(limb, n, s);
                        let a: AFrag = std::array::from_fn(|lane| {
                            let w = &regs[lane];
                            [w[0][2 * s], w[1][2 * s], w[0][2 * s + 1], w[1][2 * s + 1]]
                        });
                        if s < 2 {
                            mma(&mut acc[0], &a, &b);
                        } else if s == 4 || s == 5 || s == 7 {
                            mma(&mut acc[1], &a, &b);
                        } else {
                            let masked = |keep: bool| -> AFrag {
                                std::array::from_fn(|lane| {
                                    let c = lane % 4;
                                    let m0 = v1_group0_mask(2 * s, c);
                                    let m1 = v1_group0_mask(2 * s + 1, c);
                                    let (m0, m1) = if keep { (m0, m1) } else { (!m0, !m1) };
                                    let x = a[lane];
                                    [x[0] & m0, x[1] & m0, x[2] & m1, x[3] & m1]
                                })
                            };
                            mma(&mut acc[0], &masked(true), &b);
                            mma(&mut acc[1], &masked(false), &b);
                        }
                    }
                }
                for lane in 0..32 {
                    let c = lane % 4;
                    let rows = [&staged[n * 8 + 2 * c], &staged[n * 8 + 2 * c + 1]];
                    fold(
                        &mut out[lane][n],
                        [&acc[0][lane], &acc[1][lane]],
                        &scales[lane],
                        rows.map(|row| row.sum),
                        rows.map(|row| row.down),
                    );
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// v2: salt_v2_imma2_split_act + salt_v2_imma2_rows{8,16}_f32.

const V2_SLOTS: usize = 11;
const V2_LIMB_WORDS: usize = V2_SLOTS * 64;
const V2_TILE_WORDS: usize = 2 * 3 * V2_LIMB_WORDS;
const V2_META_ROWS: usize = 16;
const ZERO_TRIT_WORD: u32 = 0x7979_7979;

fn v2_slot_step(slot: usize) -> usize {
    if slot < 2 {
        slot
    } else if slot < 8 {
        2 + (slot - 2) / 2
    } else {
        slot - 3
    }
}

fn v2_slot_group(slot: usize) -> usize {
    if slot < 2 {
        0
    } else if slot < 8 {
        (slot - 2) & 1
    } else {
        1
    }
}

fn v2_column(step: usize, c: usize, half: usize, i: usize) -> usize {
    if step == 2 || (step == 7 && half == 0) {
        let slot = if step == 2 { half } else { 2 };
        return 20 * (c + 4 * slot) + 5 * i + 4;
    }
    if step == 7 {
        return 240 + 4 * c + i;
    }
    let slot = if step < 2 {
        0
    } else if step < 5 {
        1
    } else {
        2
    };
    let first = if step == 0 || step == 3 || step == 5 {
        0
    } else {
        2
    };
    20 * (c + 4 * slot) + 5 * (first + half) + i
}

/// Word offset of (slot, reader lane) inside one limb's block: slots 2q and
/// 2q + 1 interleave per lane, 16 bytes each; slot 10 follows alone.
fn v2_slot_offset(slot: usize, reader: usize) -> usize {
    if slot < 10 {
        (slot >> 1) * 128 + reader * 4 + (slot & 1) * 2
    } else {
        640 + reader * 2
    }
}

/// `salt_v2_imma2_split_act` over the whole activation: the fragment words and
/// per (tile, row of 16) `{sum0, sum1, bits(2^-E0), bits(2^-E1)}`.
fn v2_split(launch: &Launch<'_>) -> (Vec<u32>, Vec<[u32; 4]>) {
    let tiles = launch.weights.tiles_per_row();
    let n_tiles = launch.m.div_ceil(8);
    // Poison everything the split does not write: the GEMM must not read it.
    let mut frags = vec![0xDEAD_BEEFu32; tiles * V2_TILE_WORDS];
    let mut meta = vec![[0xDEAD_BEEFu32; 4]; tiles * V2_META_ROWS];
    for tile in 0..tiles {
        for n in 0..n_tiles {
            for g in 0..8 {
                let row = quantize_tile_row(launch.act_tile(n * 8 + g, tile));
                for q in 0..V2_SLOTS * 4 {
                    let (slot, c) = (q >> 2, q & 3);
                    let (step, group) = (v2_slot_step(slot), v2_slot_group(slot));
                    let halves = [0, 1].map(|half| {
                        std::array::from_fn(|i| {
                            let col = v2_column(step, c, half, i);
                            if col >> 7 == group {
                                row.values[col]
                            } else {
                                0
                            }
                        })
                    });
                    let base = tile * V2_TILE_WORDS + n * 3 * V2_LIMB_WORDS;
                    for l in 0..3 {
                        let at = base + l * V2_LIMB_WORDS + v2_slot_offset(slot, g * 4 + c);
                        frags[at] = limb_word(halves[0], l);
                        frags[at + 1] = limb_word(halves[1], l);
                    }
                }
                meta[(tile * 2 + n) * 8 + g] = [
                    row.sum[0] as u32,
                    row.sum[1] as u32,
                    row.down[0].to_bits(),
                    row.down[1].to_bits(),
                ];
            }
        }
    }
    (frags, meta)
}

/// v2's sixteen registers of one row in step order.
fn v2_registers(words: &[u32; 4], c: usize) -> [u32; 16] {
    let (q0, d0) = digits_word(words[0]);
    let (q1, d1) = digits_word(words[1]);
    let (q2, d2) = digits_word(words[2]);
    let tail = digits_tail(words[3], c as u32);
    [
        q0[0], q0[1], q0[2], q0[3], d0, d1, q1[0], q1[1], q1[2], q1[3], q2[0], q2[1], q2[2], q2[3],
        d2, tail,
    ]
}

fn v2_warp(
    launch: &Launch<'_>,
    frags: &[u32],
    meta: &[[u32; 4]],
    warp: usize,
    split: usize,
) -> Vec<Vec<[f32; 4]>> {
    let n_tiles = launch.m.div_ceil(8);
    let mut out = vec![vec![[0.0f32; 4]; n_tiles]; 32];
    for tile in launch.tile_range(split) {
        for p in 0..launch.most(warp, tile) {
            let mut regs = [[[0u32; 16]; 2]; 32];
            let mut scales = [[[0.0f32; 2]; 2]; 32];
            for lane in 0..32 {
                let (words, lane_scales) =
                    lane_plane_words(launch, warp, tile, p, lane, ZERO_TRIT_WORD);
                regs[lane] = [0, 1].map(|r| v2_registers(&words[r], lane % 4));
                scales[lane] = lane_scales;
            }
            for n in 0..n_tiles {
                let mut acc = [[[0i32; 4]; 32]; 2];
                for limb in 0..3 {
                    if limb > 0 {
                        shift8(&mut acc[0]);
                        shift8(&mut acc[1]);
                    }
                    let base = tile * V2_TILE_WORDS + (n * 3 + limb) * V2_LIMB_WORDS;
                    for slot in 0..V2_SLOTS {
                        let s = v2_slot_step(slot);
                        // What the GEMM's uint4 pair / uint2 loads hand lane `lane`.
                        let b: BFrag = std::array::from_fn(|lane| {
                            let at = base + v2_slot_offset(slot, lane);
                            [frags[at], frags[at + 1]]
                        });
                        let a: AFrag = std::array::from_fn(|lane| {
                            let w = &regs[lane];
                            [w[0][2 * s], w[1][2 * s], w[0][2 * s + 1], w[1][2 * s + 1]]
                        });
                        mma(&mut acc[v2_slot_group(slot)], &a, &b);
                    }
                }
                for lane in 0..32 {
                    let c = lane % 4;
                    let rows = [
                        meta[(tile * 2 + n) * 8 + 2 * c],
                        meta[(tile * 2 + n) * 8 + 2 * c + 1],
                    ];
                    fold(
                        &mut out[lane][n],
                        [&acc[0][lane], &acc[1][lane]],
                        &scales[lane],
                        rows.map(|row| [row[0] as i32, row[1] as i32]),
                        rows.map(|row| [f32::from_bits(row[2]), f32::from_bits(row[3])]),
                    );
                }
            }
        }
    }
    out
}

fn run_v1(launch: &Launch<'_>) -> Vec<f32> {
    launch.run(v1_warp)
}

fn run_v2(launch: &Launch<'_>) -> Vec<f32> {
    let (frags, meta) = v2_split(launch);
    launch.run(|launch, warp, split| v2_warp(launch, &frags, &meta, warp, split))
}

/// `[m, rows]` f64 reference outputs and each activation row's peak magnitude.
fn reference(weights: &Weights, act: &[f32], m: usize) -> (Vec<f64>, Vec<f64>) {
    let (rows, columns) = (weights.rows, weights.columns);
    let mut out = vec![0.0f64; m * rows];
    for a in 0..m {
        let x = &act[a * columns..(a + 1) * columns];
        for r in 0..rows {
            out[a * rows + r] = weights.dense[r * columns..(r + 1) * columns]
                .iter()
                .zip(x)
                .map(|(w, &v)| w * f64::from(v))
                .sum();
        }
    }
    let peaks = out
        .chunks(rows)
        .map(|row| row.iter().fold(0.0f64, |p, v| p.max(v.abs())))
        .collect();
    (out, peaks)
}

fn worst_error(got: &[f32], want: &[f64], peaks: &[f64], rows: usize) -> f64 {
    got.iter()
        .zip(want)
        .enumerate()
        .map(|(index, (&g, &w))| (f64::from(g) - w).abs() / peaks[index / rows])
        .fold(0.0, f64::max)
}

type Planes = fn(usize) -> usize;

// ---------------------------------------------------------------------------
// Tests.

#[test]
fn digit_arithmetic_is_exact_for_every_b3_byte() {
    // digits2 on every pair of canonical bytes.
    for low in 0..243u32 {
        for high in 0..243u32 {
            let (lo, hi, top) = digits2(low | (high << 16));
            let (dl, dh) = (base3_digits(low), base3_digits(high));
            assert_eq!(
                lo.to_le_bytes(),
                [0, 1, 2, 3].map(|d| dl[d] as u8),
                "{low}/{high}"
            );
            assert_eq!(
                hi.to_le_bytes(),
                [0, 1, 2, 3].map(|d| dh[d] as u8),
                "{low}/{high}"
            );
            assert_eq!(top, dl[4] | (dh[4] << 16), "{low}/{high}");
        }
    }
    // digits_word and digits_tail on words of canonical bytes, every lane.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..20_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bytes = [0, 1, 2, 3].map(|i| ((state >> (16 * i)) % 243) as u32);
        let word = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24);
        let (q, d) = digits_word(word);
        for b in 0..4 {
            let digits = base3_digits(bytes[b]);
            assert_eq!(q[b].to_le_bytes(), [0, 1, 2, 3].map(|i| digits[i] as u8));
            assert_eq!((d >> (8 * b)) & 0xFF, digits[4]);
        }
        let all: Vec<u32> = bytes.iter().flat_map(|&b| base3_digits(b)).collect();
        for c in 0..4u32 {
            let tail = digits_tail(word, c);
            let want: Vec<u8> = (0..4).map(|i| all[(4 * c + i) as usize] as u8).collect();
            assert_eq!(
                tail.to_le_bytes().to_vec(),
                want,
                "tail lane {c} of {word:#x}"
            );
        }
    }
    // The missing-plane stand-in decodes to digit 1 (trit 0) everywhere.
    let (q, d) = digits_word(ZERO_TRIT_WORD);
    assert!(q.iter().all(|&r| r == 0x0101_0101) && d == 0x0101_0101);
    assert!((0..4).all(|c| digits_tail(ZERO_TRIT_WORD, c) == 0x0101_0101));
}

#[test]
fn both_k_permutations_cover_every_column_once() {
    for c in 0..4 {
        let mut v1: Vec<usize> = (0..16)
            .flat_map(|reg| (0..4).map(move |i| v1_column(reg, c, i)))
            .collect();
        let mut v2: Vec<usize> = (0..8)
            .flat_map(|s| (0..2).flat_map(move |h| (0..4).map(move |i| v2_column(s, c, h, i))))
            .collect();
        v1.sort_unstable();
        v2.sort_unstable();
        v1.dedup();
        v2.dedup();
        assert_eq!(v1.len(), 64, "v1 lane {c}");
        assert_eq!(v1, v2, "lane {c}: v1 and v2 own the same columns");
    }
    // Across lanes: all 256 columns.
    let mut all: Vec<usize> = (0..4)
        .flat_map(|c| {
            (0..8).flat_map(move |s| {
                (0..2).flat_map(move |h| (0..4).map(move |i| v2_column(s, c, h, i)))
            })
        })
        .collect();
    all.sort_unstable();
    assert_eq!(all, (0..256).collect::<Vec<_>>());
    // v2's register order matches its decode: step s, half h is register 2s + h
    // of `v2_registers`, and the register covers exactly those columns.
    let bytes: Vec<u32> = (0..52).map(|b| (b * 37 + 11) % 243).collect();
    let words: Vec<u32> = bytes
        .chunks(4)
        .map(|b| b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24))
        .collect();
    let digit = |col: usize| base3_digits(bytes[col / 5])[col % 5] as u8;
    for c in 0..4 {
        let regs = v2_registers(&[words[c], words[c + 4], words[c + 8], words[12]], c);
        for s in 0..8 {
            for h in 0..2 {
                let want: Vec<u8> = (0..4).map(|i| digit(v2_column(s, c, h, i))).collect();
                assert_eq!(
                    regs[2 * s + h].to_le_bytes().to_vec(),
                    want,
                    "lane {c} step {s} half {h}"
                );
            }
        }
        let regs = v1_registers(&[words[c], words[c + 4], words[c + 8], words[12]], c);
        for (reg, value) in regs.iter().enumerate() {
            let want: Vec<u8> = (0..4).map(|i| digit(v1_column(reg, c, i))).collect();
            assert_eq!(
                value.to_le_bytes().to_vec(),
                want,
                "v1 lane {c} register {reg}"
            );
        }
    }
    // v2's pure steps: 0-1 group 0 and 5-7 group 1 on every lane; 2-4 mix.
    for s in 0..8 {
        let groups: Vec<usize> = (0..4)
            .flat_map(|c| (0..2).flat_map(move |h| (0..4).map(move |i| v2_column(s, c, h, i) >> 7)))
            .collect();
        let mixed = groups.contains(&0) && groups.contains(&1);
        assert_eq!(mixed, (2..5).contains(&s), "step {s}");
    }
}

/// Emulate the signed, natural-order Rust fragments without using the
/// historical base-three permutation or its activation row sums. Build the
/// activation scatter by source column, then gather by MMA fragment index.
fn prepared_fragments(launch: &Launch<'_>) -> Vec<f32> {
    let tiles = launch.weights.tiles_per_row();
    let batches = launch.m.div_ceil(8);
    let mut frags = vec![None; tiles * 3072];
    let mut meta = vec![0.0; tiles * 32];
    for tile in 0..tiles {
        for row in 0..8 * batches {
            let data = quantize_tile_row(launch.act_tile(row, tile));
            for group in 0..2 {
                meta[tile * 32 + row * 2 + group] = data.down[group];
                for column in (0..128).step_by(4) {
                    let values = std::array::from_fn(|i| data.values[128 * group + column + i]);
                    let lane = column / 4;
                    let pair = (row % 8 * 4 + lane % 4) * 2;
                    for limb in 0..3 {
                        let at = tile * 3072
                            + (row / 8 * 2 + group) * 768
                            + (lane / 8) * 192
                            + pair
                            + (lane / 4) % 2
                            + limb * 64;
                        assert!(frags[at].replace(limb_word(values, limb)).is_none());
                    }
                }
            }
        }
    }
    launch.run(|launch, warp, split| {
        let mut outputs = vec![vec![[0.0; 4]; batches]; 32];
        for tile in launch.tile_range(split) {
            for group in 0..2 {
                for plane in 0..launch.most(warp, tile) {
                    let weights =
                        |row: usize| launch.weights.tile(warp * 16 + row, tile).get(plane);
                    let a: [AFrag; 4] = std::array::from_fn(|step| {
                        std::array::from_fn(|lane| {
                            std::array::from_fn(|word| {
                                let row = lane / 4 + word % 2 * 8;
                                let Some(w) = weights(row) else { return 0 };
                                let col = 128 * group + step * 32 + word / 2 * 16 + lane % 4 * 4;
                                u32::from_le_bytes(std::array::from_fn(|i| {
                                    let byte = (col + i) / 5;
                                    let b = w.words[byte / 4].to_le_bytes()[byte % 4];
                                    (base3_digits(u32::from(b))[(col + i) % 5] as i8 - 1) as u8
                                }))
                            })
                        })
                    });
                    for batch in 0..batches {
                        let mut accum = [[0; 4]; 32];
                        for limb in 0..3 {
                            if limb != 0 {
                                shift8(&mut accum);
                            }
                            for step in 0..4 {
                                let b: BFrag = std::array::from_fn(|lane| {
                                    let base = tile * 3072
                                        + batch * 1536
                                        + group * 768
                                        + step * 192
                                        + limb * 64
                                        + lane * 2;
                                    [frags[base].unwrap(), frags[base + 1].unwrap()]
                                });
                                mma(&mut accum, &a[step], &b);
                            }
                        }
                        for lane in 0..32 {
                            for j in 0..4 {
                                let row = lane / 4 + (j / 2) * 8;
                                let token = batch * 8 + lane % 4 * 2 + j % 2;
                                if let Some(w) = weights(row) {
                                    let x = meta[(tile * 16 + token) * 2 + group];
                                    outputs[lane][batch][j] +=
                                        (accum[lane][j] as f32 * x) * w.scales[group];
                                }
                            }
                        }
                    }
                }
            }
        }
        outputs
    })
}

/// Independent integer dot and f32 accumulation. This deliberately skips
/// register assembly, lane permutations and per-limb matrix products.
fn scalar_groups(launch: &Launch<'_>) -> Vec<f32> {
    let rows = launch.weights.rows;
    let mut partial = vec![0.; launch.splits * rows * launch.m];
    for split in 0..launch.splits {
        for tile in launch.tile_range(split) {
            for token in 0..launch.m {
                let activation = launch.act_tile(token, tile).unwrap();
                for group in 0..2 {
                    let x = &activation[group * 128..(group + 1) * 128];
                    let peak = x.iter().fold(0.0f32, |v, t| v.max(t.abs()));
                    let exp = if peak == 0. {
                        126
                    } else {
                        (21 - peak.log2().floor() as i32).min(126)
                    };
                    let scale = 2.0_f64.powi(exp);
                    let q: [i64; 128] =
                        std::array::from_fn(|i| (f64::from(x[i]) * scale).round_ties_even() as i64);
                    for row in 0..rows {
                        for w in launch.weights.tile(row, tile) {
                            let mut dot = 0i64;
                            for (i, v) in q.iter().enumerate() {
                                let j = i + 128 * group;
                                let offset = j / 5;
                                let byte = w.words[offset / 4].to_le_bytes()[offset % 4];
                                let digit = byte / [1, 3, 9, 27, 81][j % 5] % 3;
                                dot += v * (i64::from(digit) - 1);
                            }
                            let contribution =
                                i32::try_from(dot).unwrap() as f32 * scale.recip() as f32;
                            partial[(split * launch.m + token) * rows + row] +=
                                contribution * w.scales[group];
                        }
                    }
                }
            }
        }
    }
    launch.reduce(&partial)
}

#[test]
fn native_fragments_match_signed_dots_at_all_small_batch_sizes() {
    for (columns, splits) in [(256, 1), (1792, 3), (5120, 7)] {
        let w = weights(32, columns, |tile| (tile * 7) % 3 + 1);
        let mut x = spiky_activation(16, columns);
        x[128..256].fill(0.);
        x[0] = 1.;
        x[1] = 1.5 / 2097152.;
        x[2] = -2.5 / 2097152.;
        for m in 1..=16 {
            let launch = Launch {
                weights: &w,
                act: &x[..m * columns],
                m,
                splits,
            };
            let got = prepared_fragments(&launch);
            let want = scalar_groups(&launch);
            assert_eq!(got.len(), want.len());
            for (i, (g, r)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.to_bits(), r.to_bits(), "k={columns} m={m} at {i}");
            }
        }
    }
}

/// v2 against v1 bit for bit at each m of `ms` (ascending, starting at 1) over
/// ragged (1-3 planes), single-plane, three-plane, per-row mixed, one-tile and
/// K-split shapes, smooth and spiky activations; row 0 must not depend on m.
fn check_v2_matches_v1(ms: &[usize]) {
    let shapes: [(&str, usize, usize, Planes, &[usize]); 6] = [
        ("ragged", 32, 1024, |tile| tile % 3 + 1, &[1, 2]),
        ("single", 48, 512, |_| 1, &[1, 2]),
        ("deep", 16, 1536, |_| 3, &[1, 3]),
        ("mixed-rows", 16, 768, |tile| (tile * 7) % 3 + 1, &[1, 2, 3]),
        ("one-tile", 16, 256, |tile| tile % 2 + 1, &[1]),
        ("splits", 16, 2560, |tile| tile % 2 + 1, &[1, 4, 8]),
    ];
    for (label, rows, columns, planes, splits_list) in shapes {
        let weights = weights(rows, columns, planes);
        for (kind, full) in [
            ("smooth", smooth_activation(16, columns)),
            ("spiky", spiky_activation(16, columns)),
        ] {
            for &splits in splits_list {
                let mut first_row: Option<Vec<u32>> = None;
                for &m in ms {
                    let launch = Launch {
                        weights: &weights,
                        act: &full[..m * columns],
                        m,
                        splits,
                    };
                    let v1 = run_v1(&launch);
                    let v2 = run_v2(&launch);
                    for (index, (a, b)) in v1.iter().zip(&v2).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{label} {kind} splits {splits} m {m} output {index}: v1 {a} v2 {b}"
                        );
                    }
                    // Batch invariance: row 0 does not depend on m.
                    let bits: Vec<u32> = v2[..rows].iter().map(|v| v.to_bits()).collect();
                    let first = first_row.get_or_insert_with(|| bits.clone());
                    assert_eq!(&bits, first, "{label} {kind} m {m}: row 0 moved");
                }
            }
        }
    }
}

/// The fast-tier sweep: m = 1 and 3, both sides of the n-tile boundary (8, 9)
/// and the largest m (16), so both GEMM instantiations, partial and full
/// n-tiles. The emulation is slow in a debug build, so every m from 1 to 16 runs
/// in [`v2_is_bit_identical_to_v1_for_every_small_m`] (ignored; run it in
/// release).
#[test]
fn v2_is_bit_identical_to_v1_at_the_n_tile_boundaries() {
    check_v2_matches_v1(&[1, 3, 8, 9, 16]);
}

/// Every m from 1 to 16:
///
/// ```text
/// cargo test --release --locked -p tritium-cuda --test salt_v2_imma_emulation -- \
///     --ignored --exact v2_is_bit_identical_to_v1_for_every_small_m
/// ```
#[test]
#[ignore = "about three times the fast-tier sweep's emulation work; run in release"]
fn v2_is_bit_identical_to_v1_for_every_small_m() {
    check_v2_matches_v1(&(1..=16).collect::<Vec<_>>());
}

#[test]
fn both_stay_within_the_fast_tier_of_an_f64_reference() {
    let shapes: [(&str, usize, usize, Planes); 3] = [
        ("ragged", 32, 1024, |tile| tile % 3 + 1),
        ("deep", 16, 4096, |_| 3),
        ("single", 16, 5120, |_| 1),
    ];
    for (label, rows, columns, planes) in shapes {
        let weights = weights(rows, columns, planes);
        for (kind, full) in [
            ("smooth", smooth_activation(16, columns)),
            ("spiky", spiky_activation(16, columns)),
        ] {
            for m in [1usize, 8, 16] {
                let act = &full[..m * columns];
                let launch = Launch {
                    weights: &weights,
                    act,
                    m,
                    splits: 1,
                };
                let (want, peaks) = reference(&weights, act, m);
                let v1 = worst_error(&run_v1(&launch), &want, &peaks, rows);
                let v2 = worst_error(&run_v2(&launch), &want, &peaks, rows);
                eprintln!(
                    "{label:7} {kind:6} m {m:2}: peak-relative error v1 {v1:.2e} v2 {v2:.2e}"
                );
                assert!(
                    v1 <= 1e-5 && v2 <= 1e-5,
                    "{label} {kind} m {m}: {v1:.3e} / {v2:.3e}"
                );
            }
        }
    }
}

/// The error budget of fewer activation limbs. Integer sums are exact, so the
/// only error is the activation rounding: with `bits` significant bits (sign
/// included) per 128-column group, each value rounds to a multiple of
/// 2^(exponent of the peak + 2 - bits). The kernels' three int8 limbs carry 23
/// bits (the peak scaled into [2^21, 2^22), the float adder's exact rounding
/// range). Two limbs hold at most 16 (the peak in [2^14, 2^15), an optimistic
/// bound: balanced limbs overflow above 32639), and even that misses the fast
/// tier's 1e-5 by more than ten times, on smooth and on spiky input.
#[test]
fn two_activation_limbs_would_break_the_fast_tier() {
    let columns = 5120;
    let weights = weights(16, columns, |_| 1);
    let worst_for = |bits: i32, act: &[f32], m: usize| {
        let (want, peaks) = reference(&weights, act, m);
        let mut rounded = act.to_vec();
        for group in rounded.chunks_mut(SCALE_GROUP) {
            let peak = group.iter().fold(0.0f32, |p, v| p.max(v.abs()));
            if peak == 0.0 {
                continue;
            }
            // 2^E with peak * 2^E in [2^(bits-2), 2^(bits-1)).
            let e = bits - 2 - peak.log2().floor() as i32;
            let scale = 2.0f64.powi(e);
            for v in group.iter_mut() {
                *v = ((f64::from(*v) * scale).round_ties_even() / scale) as f32;
            }
        }
        let got: Vec<f32> = (0..m)
            .flat_map(|a| {
                let x = &rounded[a * columns..(a + 1) * columns];
                (0..weights.rows)
                    .map(|r| {
                        weights.dense[r * columns..(r + 1) * columns]
                            .iter()
                            .zip(x)
                            .map(|(w, &v)| w * f64::from(v))
                            .sum::<f64>() as f32
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        worst_error(&got, &want, &peaks, weights.rows)
    };
    let spiky = spiky_activation(4, columns);
    let smooth = smooth_activation(4, columns);
    let three = worst_for(23, &spiky, 4);
    let two = worst_for(16, &spiky, 4);
    let two_smooth = worst_for(16, &smooth, 4);
    eprintln!(
        "peak-relative error: 3 limbs (23 bits) {three:.2e}; 2 limbs (16 bits) spiky {two:.2e}, \
         smooth {two_smooth:.2e}"
    );
    assert!(three <= 1e-5, "three limbs: {three:.3e}");
    assert!(
        two > 1e-5 && two_smooth > 1e-5,
        "two limbs unexpectedly fit the bound: {two:.3e} / {two_smooth:.3e}"
    );
}

#[test]
fn non_finite_activations_reach_the_same_outputs() {
    let columns = 512;
    let weights = weights(16, columns, |_| 1);
    let mut act = smooth_activation(3, columns);
    act[columns + 300] = f32::NAN;
    act[2 * columns + 7] = f32::INFINITY;
    let launch = Launch {
        weights: &weights,
        act: &act,
        m: 3,
        splits: 1,
    };
    let (v1, v2) = (run_v1(&launch), run_v2(&launch));
    for (index, (a, b)) in v1.iter().zip(&v2).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "output {index}: {a} vs {b}");
        if a.is_finite() {
            assert_eq!(a.to_bits(), b.to_bits(), "output {index}");
        }
    }
    assert!(v2[..16].iter().all(|v| v.is_finite()), "row 0 is clean");
    assert!(
        v2[16..32].iter().all(|v| v.is_nan()),
        "row 1 carries its NaN"
    );
    assert!(
        v2[32..].iter().all(|v| !v.is_finite()),
        "row 2 carries its infinity"
    );
}
