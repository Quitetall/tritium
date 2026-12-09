//! ggml block formats read on the host: Q8_0 projections executed in place, plus
//! row dequantisers for the Q8_0, IQ4_NL and BF16 payloads of a llama.cpp GGUF.
//!
//! [`HostQ8Linear`] keeps a `[n_out, k_in]` matrix in its Q8_0 bytes (34 bytes per
//! 32 weights, about a quarter of fp32) and contracts it against **fp32**
//! activations: each weight block is expanded to `d · q` and multiplied with the
//! unquantised input. That is the reference function of the file. llama.cpp
//! instead quantises the activations to Q8 before an integer dot product, so the
//! two agree closely but not bit for bit.
//!
//! Block layouts (`ggml-common.h`):
//!
//! - Q8_0 (type 8): `f16 d; i8 qs[32]`, value `j` is `d · qs[j]`.
//! - IQ4_NL (type 20): `f16 d; u8 qs[16]`, value `j < 16` is
//!   `d · KVALUES[qs[j] & 15]` and value `j + 16` is `d · KVALUES[qs[j] >> 4]`.

use half::{bf16, f16};
use rayon::prelude::*;

use crate::error::NnError;

/// Weights per Q8_0 block.
pub(crate) const Q8_0_BLOCK: usize = 32;
/// Bytes per Q8_0 block.
pub(crate) const Q8_0_BLOCK_BYTES: usize = 34;
/// Weights per IQ4_NL block.
pub(crate) const IQ4_NL_BLOCK: usize = 32;
/// Bytes per IQ4_NL block.
pub(crate) const IQ4_NL_BLOCK_BYTES: usize = 18;

/// `kvalues_iq4nl` from `ggml-common.h`.
const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Bytes in one Q8_0 row of `cols` weights.
///
/// # Errors
/// [`NnError::Shape`] when `cols` is not a whole number of blocks.
pub(crate) fn q8_0_row_bytes(cols: usize) -> Result<usize, NnError> {
    if cols == 0 || !cols.is_multiple_of(Q8_0_BLOCK) {
        return Err(NnError::Shape {
            expected: Q8_0_BLOCK,
            got: cols,
        });
    }
    Ok(cols / Q8_0_BLOCK * Q8_0_BLOCK_BYTES)
}

/// Bytes in one IQ4_NL row of `cols` weights.
///
/// # Errors
/// [`NnError::Shape`] when `cols` is not a whole number of blocks.
pub(crate) fn iq4_nl_row_bytes(cols: usize) -> Result<usize, NnError> {
    if cols == 0 || !cols.is_multiple_of(IQ4_NL_BLOCK) {
        return Err(NnError::Shape {
            expected: IQ4_NL_BLOCK,
            got: cols,
        });
    }
    Ok(cols / IQ4_NL_BLOCK * IQ4_NL_BLOCK_BYTES)
}

/// Dequantise Q8_0 blocks: `out.len()` values from `src` (`dequantize_row_q8_0`).
///
/// # Errors
/// [`NnError::Shape`] when the lengths do not describe whole blocks.
pub(crate) fn dequantize_q8_0(src: &[u8], out: &mut [f32]) -> Result<(), NnError> {
    let blocks = q8_0_row_bytes(out.len())? / Q8_0_BLOCK_BYTES;
    if src.len() != blocks * Q8_0_BLOCK_BYTES {
        return Err(NnError::Shape {
            expected: blocks * Q8_0_BLOCK_BYTES,
            got: src.len(),
        });
    }
    for (block, values) in src
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q8_0_BLOCK>().0)
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for (value, &q) in values.iter_mut().zip(&block[2..]) {
            *value = f32::from(q as i8) * d;
        }
    }
    Ok(())
}

/// Dequantise IQ4_NL blocks: `out.len()` values from `src` (`dequantize_row_iq4_nl`).
///
/// # Errors
/// [`NnError::Shape`] when the lengths do not describe whole blocks.
pub(crate) fn dequantize_iq4_nl(src: &[u8], out: &mut [f32]) -> Result<(), NnError> {
    let blocks = iq4_nl_row_bytes(out.len())? / IQ4_NL_BLOCK_BYTES;
    if src.len() != blocks * IQ4_NL_BLOCK_BYTES {
        return Err(NnError::Shape {
            expected: blocks * IQ4_NL_BLOCK_BYTES,
            got: src.len(),
        });
    }
    for (block, values) in src
        .as_chunks::<IQ4_NL_BLOCK_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<IQ4_NL_BLOCK>().0)
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let (low, high) = values.split_at_mut(IQ4_NL_BLOCK / 2);
        for ((&q, lo), hi) in block[2..].iter().zip(low).zip(high) {
            *lo = d * f32::from(IQ4_NL_VALUES[usize::from(q & 0x0f)]);
            *hi = d * f32::from(IQ4_NL_VALUES[usize::from(q >> 4)]);
        }
    }
    Ok(())
}

/// Widen little-endian BF16 values to f32 (exact).
///
/// # Errors
/// [`NnError::Shape`] when `src` is not `2 · out.len()` bytes.
pub(crate) fn dequantize_bf16(src: &[u8], out: &mut [f32]) -> Result<(), NnError> {
    if src.len() != out.len() * 2 {
        return Err(NnError::Shape {
            expected: out.len() * 2,
            got: src.len(),
        });
    }
    for (value, bytes) in out.iter_mut().zip(src.as_chunks::<2>().0) {
        *value = bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
    }
    Ok(())
}

/// A bias-free `[n_out, k_in]` projection held in Q8_0 bytes, contracted against
/// fp32 activations (no activation quantisation).
#[derive(Clone)]
pub struct HostQ8Linear {
    n_out: usize,
    k_in: usize,
    row_bytes: usize,
    data: Vec<u8>,
    /// Round each activation row to Q8_0 (per 32-block absmax, as llama.cpp's
    /// `quantize_row_q8_0`) before the contraction; off by default.
    q8_activations: bool,
}

impl core::fmt::Debug for HostQ8Linear {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostQ8Linear")
            .field("n_out", &self.n_out)
            .field("k_in", &self.k_in)
            .finish_non_exhaustive()
    }
}

impl HostQ8Linear {
    /// Wrap row-major Q8_0 bytes of an `[n_out, k_in]` matrix (each row is
    /// `k_in / 32` blocks).
    ///
    /// # Errors
    /// [`NnError::Shape`] for a zero dimension, a width that is not a whole
    /// number of blocks, or a byte length that disagrees with the geometry;
    /// [`NnError::Backend`] for a non-finite block scale.
    pub fn new(data: Vec<u8>, n_out: usize, k_in: usize) -> Result<Self, NnError> {
        let row_bytes = q8_0_row_bytes(k_in)?;
        let expected = n_out.checked_mul(row_bytes).ok_or(NnError::Shape {
            expected: usize::MAX,
            got: data.len(),
        })?;
        if n_out == 0 || data.len() != expected {
            return Err(NnError::Shape {
                expected,
                got: data.len(),
            });
        }
        if data
            .as_chunks::<Q8_0_BLOCK_BYTES>()
            .0
            .iter()
            .any(|block| !f16::from_le_bytes([block[0], block[1]]).is_finite())
        {
            return Err(NnError::Backend(
                "Q8_0 projection has a non-finite block scale".into(),
            ));
        }
        Ok(Self {
            n_out,
            k_in,
            row_bytes,
            data,
            q8_activations: false,
        })
    }

    /// Opt in to llama.cpp's activation arithmetic: every activation row is rounded
    /// to Q8_0 blocks (`d = amax / 127`, `q = round(x / d)`) before the dot product,
    /// as ggml does for a Q8_0 weight. A diagnostic for separating that rounding
    /// from real disagreement; the reference function is the default fp32 path.
    #[must_use]
    pub const fn with_q8_activations(mut self, on: bool) -> Self {
        self.q8_activations = on;
        self
    }

    /// Output feature count.
    #[must_use]
    pub const fn n_out(&self) -> usize {
        self.n_out
    }

    /// Input feature count.
    #[must_use]
    pub const fn k_in(&self) -> usize {
        self.k_in
    }

    /// The raw Q8_0 bytes of row `row`.
    #[must_use]
    pub fn row_bytes(&self, row: usize) -> Option<&[u8]> {
        self.data
            .get(row * self.row_bytes..(row + 1) * self.row_bytes)
    }

    /// Dequantise row `row` into `out` (`k_in` values).
    ///
    /// # Errors
    /// [`NnError::Shape`] for an out-of-range row or a wrong `out` length.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<(), NnError> {
        let bytes = self.row_bytes(row).ok_or(NnError::Shape {
            expected: self.n_out,
            got: row,
        })?;
        if out.len() != self.k_in {
            return Err(NnError::Shape {
                expected: self.k_in,
                got: out.len(),
            });
        }
        dequantize_q8_0(bytes, out)
    }

    /// `out[r, n] = Σ_k act[r, k] · W[n, k]` over `m` rows, fp32 activations.
    ///
    /// # Errors
    /// [`NnError::Shape`] on buffer-length mismatch.
    pub fn forward(&self, act: &[f32], m: usize, out: &mut [f32]) -> Result<(), NnError> {
        let k = self.k_in;
        let n_out = self.n_out;
        if act.len() != m * k {
            return Err(NnError::Shape {
                expected: m * k,
                got: act.len(),
            });
        }
        if out.len() != m * n_out {
            return Err(NnError::Shape {
                expected: m * n_out,
                got: out.len(),
            });
        }
        if m == 0 {
            return Ok(());
        }
        let rounded;
        let act = if self.q8_activations {
            rounded = round_to_q8_0(act);
            &rounded[..]
        } else {
            act
        };
        if m == 1 {
            out.par_iter_mut()
                .zip(self.data.par_chunks_exact(self.row_bytes))
                .for_each(|(slot, row)| *slot = q8_0_dot(row, act));
            return Ok(());
        }
        // Channel-major scratch so each worker owns one weight row for all tokens.
        let mut transposed = vec![0.0f32; m * n_out];
        transposed
            .par_chunks_exact_mut(m)
            .zip(self.data.par_chunks_exact(self.row_bytes))
            .for_each(|(column, row)| {
                for (token, slot) in column.iter_mut().enumerate() {
                    *slot = q8_0_dot(row, &act[token * k..(token + 1) * k]);
                }
            });
        for (n, column) in transposed.chunks_exact(m).enumerate() {
            for (token, &value) in column.iter().enumerate() {
                out[token * n_out + n] = value;
            }
        }
        Ok(())
    }
}

/// `x` rounded through Q8_0 blocks (`quantize_row_q8_0_ref`): `d = amax / 127`,
/// `q = round(x · (1/d))`, value `q · d` with `d` stored as f16.
fn round_to_q8_0(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (src, dst) in x
        .as_chunks::<Q8_0_BLOCK>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q8_0_BLOCK>().0)
    {
        let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let d16 = f16::from_f32(d).to_f32();
        for (o, &v) in dst.iter_mut().zip(src) {
            *o = (v * id).round() * d16;
        }
    }
    out
}

/// Dot product of one Q8_0 row with fp32 `x`: `Σ_b d_b · Σ_j q_bj · x_bj`.
#[inline]
fn q8_0_dot(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, xs) in row
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<Q8_0_BLOCK>().0)
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let mut acc = 0.0f32;
        for (&q, &xv) in block[2..].iter().zip(xs) {
            acc += f32::from(q as i8) * xv;
        }
        total += d * acc;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q8_block(d: f32, qs: [i8; 32]) -> Vec<u8> {
        let mut block = f16::from_f32(d).to_le_bytes().to_vec();
        block.extend(qs.iter().map(|&q| q as u8));
        block
    }

    #[test]
    fn q8_0_dequantises_scale_times_code() {
        let mut qs = [0i8; 32];
        for (j, q) in qs.iter_mut().enumerate() {
            *q = j as i8 - 16;
        }
        qs[0] = -128;
        qs[31] = 127;
        let bytes = q8_block(0.5, qs);
        let mut out = [0.0f32; 32];
        dequantize_q8_0(&bytes, &mut out).unwrap();
        for (j, &v) in out.iter().enumerate() {
            assert_eq!(v, f32::from(qs[j]) * 0.5, "lane {j}");
        }
    }

    #[test]
    fn iq4_nl_low_nibbles_fill_the_first_half() {
        let mut bytes = f16::from_f32(2.0).to_le_bytes().to_vec();
        // qs[j] = (hi = 15 - j) << 4 | (lo = j)
        bytes.extend((0..16u8).map(|j| ((15 - j) << 4) | j));
        let mut out = [0.0f32; 32];
        dequantize_iq4_nl(&bytes, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], 2.0 * f32::from(IQ4_NL_VALUES[j]), "low {j}");
            assert_eq!(
                out[j + 16],
                2.0 * f32::from(IQ4_NL_VALUES[15 - j]),
                "high {j}"
            );
        }
    }

    #[test]
    fn q8_linear_matches_its_dequantised_matrix() {
        let (n_out, k_in, m) = (5, 64, 3);
        let mut data = Vec::new();
        for row in 0..n_out {
            for block in 0..2 {
                let mut qs = [0i8; 32];
                for (j, q) in qs.iter_mut().enumerate() {
                    *q = ((row * 37 + block * 11 + j * 7) % 255) as i8;
                }
                data.extend(q8_block(0.01 * (row + block + 1) as f32, qs));
            }
        }
        let linear = HostQ8Linear::new(data, n_out, k_in).unwrap();
        let act: Vec<f32> = (0..m * k_in)
            .map(|i| ((i * 13) % 17) as f32 - 8.0)
            .collect();
        let mut out = vec![0.0f32; m * n_out];
        linear.forward(&act, m, &mut out).unwrap();
        let mut row = vec![0.0f32; k_in];
        for n in 0..n_out {
            linear.dequantize_row(n, &mut row).unwrap();
            for r in 0..m {
                let want: f64 = row
                    .iter()
                    .zip(&act[r * k_in..(r + 1) * k_in])
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum();
                let got = f64::from(out[r * n_out + n]);
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "{got} {want}"
                );
            }
        }
        let mut single = vec![0.0f32; n_out];
        linear.forward(&act[..k_in], 1, &mut single).unwrap();
        assert_eq!(single, out[..n_out]);
    }

    #[test]
    fn q8_linear_rejects_bad_geometry() {
        assert!(HostQ8Linear::new(vec![0; 34], 1, 31).is_err());
        assert!(HostQ8Linear::new(vec![0; 33], 1, 32).is_err());
        let mut nan = f16::NAN.to_le_bytes().to_vec();
        nan.extend([0u8; 32]);
        assert!(HostQ8Linear::new(nan, 1, 32).is_err());
    }
}
