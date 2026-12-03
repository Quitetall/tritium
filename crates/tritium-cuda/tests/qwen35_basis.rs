//! Gates for the two kernels a Hadamard-folded checkpoint adds to the resident
//! Qwen executor.
//!
//! `q35_signed_fwht_rows` must equal the host transform bit for bit: it is only
//! additions, subtractions, one multiply by `1/sqrt(block)` and sign flips, in the
//! host's order, so there is nothing to reassociate. A folded model's projections
//! are fed its output and its token rows are restored by its inverse, which makes
//! any difference here a different function, not a rounding choice.
//!
//! `q35_dense_gemv_rows` reduces in a tree, so it is gated on relative error.
#![cfg(feature = "cuda")]

use tritium_core::fwht_normalized;
use tritium_cuda::CudaBackend;

fn signs(width: usize) -> Vec<f32> {
    (0..width)
        .map(|i| if (i * 7 + 3) % 5 < 2 { -1.0 } else { 1.0 })
        .collect()
}

fn values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 6.0
        })
        .collect()
}

/// `SignedBlockHadamard::rotate` (`H·(D·x)`) or `unrotate` (`D·(H·w)`) per row.
fn host(values: &[f32], signs: &[f32], block: usize, inverse: bool) -> Vec<f32> {
    let mut out = values.to_vec();
    for row in out.chunks_exact_mut(signs.len()) {
        if !inverse {
            for (value, sign) in row.iter_mut().zip(signs) {
                *value *= sign;
            }
        }
        for slice in row.chunks_exact_mut(block) {
            fwht_normalized(slice);
        }
        if inverse {
            for (value, sign) in row.iter_mut().zip(signs) {
                *value *= sign;
            }
        }
    }
    out
}

#[test]
fn the_device_transform_is_the_host_transform_bit_for_bit() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping signed Hadamard parity: no CUDA device");
        return;
    };
    // The Bonsai widths at its block, a wide row count, and small blocks whose
    // thread count is below a warp and whose log2 is odd (the 1/sqrt(2) scale).
    for (width, block, rows) in [
        (5120usize, 1024usize, 1usize),
        (6144, 1024, 1),
        (17408, 1024, 1),
        (5120, 1024, 64),
        (17408, 1024, 16),
        (96, 32, 3),
        (64, 8, 5),
        (16, 2, 2),
    ] {
        let signs = signs(width);
        let input = values(rows * width, (width * 31 + rows) as u32);
        for inverse in [false, true] {
            let got = cuda
                .qwen35_signed_fwht_rows(&input, &signs, block, inverse)
                .expect("device transform");
            let want = host(&input, &signs, block, inverse);
            let differing = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "width {width} block {block} rows {rows} inverse {inverse}: {differing} values differ"
            );
        }
    }
}

#[test]
fn the_inverse_restores_a_rotated_row() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping signed Hadamard round trip: no CUDA device");
        return;
    };
    let signs = signs(5120);
    let input = values(4 * 5120, 9);
    let rotated = cuda
        .qwen35_signed_fwht_rows(&input, &signs, 1024, false)
        .unwrap();
    assert_ne!(rotated, input, "a nontrivial basis must move the rows");
    let restored = cuda
        .qwen35_signed_fwht_rows(&rotated, &signs, 1024, true)
        .unwrap();
    for (index, (a, b)) in restored.iter().zip(&input).enumerate() {
        assert!((a - b).abs() < 1e-4, "value {index}: {a} vs {b}");
    }
}

#[test]
fn malformed_transform_input_is_refused() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping signed Hadamard refusals: no CUDA device");
        return;
    };
    let signs = signs(64);
    let input = values(64, 1);
    assert!(
        cuda.qwen35_signed_fwht_rows(&input, &signs, 24, false)
            .is_err()
    );
    assert!(
        cuda.qwen35_signed_fwht_rows(&input, &signs, 2048, false)
            .is_err()
    );
    assert!(
        cuda.qwen35_signed_fwht_rows(&input[..63], &signs, 8, false)
            .is_err()
    );
    assert!(
        cuda.qwen35_signed_fwht_rows(&input, &signs[..60], 8, false)
            .is_err()
    );
}

#[test]
fn the_dense_gate_kernel_tracks_a_host_dot_product() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping dense gate parity: no CUDA device");
        return;
    };
    // The Bonsai gate shape, then widths that are not a multiple of the block's
    // thread count and a single row.
    for (rows, k, m) in [
        (48usize, 5120usize, 1usize),
        (48, 5120, 16),
        (3, 1000, 2),
        (1, 37, 1),
    ] {
        let weight = values(rows * k, 3);
        let input = values(m * k, 5);
        let got = cuda
            .qwen35_dense_gemv_rows(&weight, &input, rows, k)
            .expect("device dense projection");
        assert_eq!(got.len(), m * rows);
        for token in 0..m {
            let x = &input[token * k..(token + 1) * k];
            for row in 0..rows {
                let w = &weight[row * k..(row + 1) * k];
                let want: f64 = w
                    .iter()
                    .zip(x)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                let magnitude: f64 = w
                    .iter()
                    .zip(x)
                    .map(|(a, b)| (f64::from(*a) * f64::from(*b)).abs())
                    .sum();
                let error = (f64::from(got[token * rows + row]) - want).abs();
                assert!(
                    error <= 1e-5 * magnitude.max(1.0),
                    "rows {rows} k {k} token {token} row {row}: {} vs {want}",
                    got[token * rows + row]
                );
            }
        }
    }
}
