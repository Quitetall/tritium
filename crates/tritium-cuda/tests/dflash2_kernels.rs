//! Gates for the kernels DFlash2 adds to the resident drafter, on synthetic data
//! against host transcriptions of z-lab's reference (`dflash/model.py`):
//!
//! - `dflash_grouped_conv` is `_grouped_dynamic_convolve`, summed in the
//!   reference's order (per tap: base then dynamic), gated on a tight relative
//!   error (the device may fuse the multiply-adds).
//! - `dflash_topk` + `dflash_select_path` are `CandidateSelector.select` at
//!   temperature 0: the top-k must equal a host sort exactly (ties to the
//!   smaller token id), and each picked candidate must be the host's argmax of
//!   the selector scores, up to a rounding margin.
#![cfg(feature = "cuda")]

use tritium_cuda::CudaBackend;

fn values(len: usize, seed: u32, spread: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * spread
        })
        .collect()
}

/// `_grouped_dynamic_convolve` for one half: `dynamic[t][o][g]` at
/// `dynamic[t * stride + offset + o * groups + g]`, `base` `[kernel, hidden]`.
#[allow(clippy::too_many_arguments)]
fn host_conv(
    x: &[f32],
    dynamic: &[f32],
    stride: usize,
    offset: usize,
    base: &[f32],
    hidden: usize,
    group: usize,
    kernel: usize,
) -> Vec<f32> {
    let rows = x.len() / hidden;
    let groups = hidden / group;
    let mut out = vec![0.0f32; x.len()];
    for o in 0..kernel.min(rows) {
        for t in 0..rows {
            for c in 0..hidden {
                let value = if t >= o { x[(t - o) * hidden + c] } else { 0.0 };
                let mut total = out[t * hidden + c];
                total += base[o * hidden + c] * value;
                total += dynamic[t * stride + offset + o * groups + c / group] * value;
                out[t * hidden + c] = total;
            }
        }
    }
    out
}

#[test]
fn grouped_dynamic_conv_matches_the_reference() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping DFlash2 convolution parity: no CUDA device");
        return;
    };
    // (rows, hidden, group, kernel): the Qwen3.8 drafter's shape at its block, a
    // kernel wider than the block, and odd small shapes.
    for (rows, hidden, group, kernel) in [
        (8usize, 5120usize, 16usize, 2usize),
        (16, 5120, 16, 2),
        (3, 64, 8, 4),
        (1, 32, 16, 2),
        (5, 48, 4, 3),
    ] {
        let groups = hidden / group;
        let stride = 2 * kernel * groups;
        let x = values(rows * hidden, (rows * 131 + hidden) as u32, 4.0);
        let dynamic = values(rows * stride, (hidden * 7 + kernel) as u32, 1.0);
        let base_all = values(2 * kernel * hidden, (group * 13 + rows) as u32, 1.0);
        for half in 0..2 {
            let offset = half * kernel * groups;
            let base = &base_all[half * kernel * hidden..(half + 1) * kernel * hidden];
            let got = cuda
                .dflash_grouped_conv(&x, &dynamic, stride, offset, base, hidden, group, kernel)
                .expect("device convolution");
            let want = host_conv(&x, &dynamic, stride, offset, base, hidden, group, kernel);
            for (index, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                    "rows {rows} hidden {hidden} group {group} kernel {kernel} half {half}: \
                     value {index} is {a}, reference {b}"
                );
            }
        }
    }
}

#[test]
fn malformed_conv_input_is_refused() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping DFlash2 convolution refusals: no CUDA device");
        return;
    };
    let x = values(2 * 32, 1, 1.0);
    let dynamic = values(2 * 8, 2, 1.0);
    let base = values(2 * 32, 3, 1.0);
    // Group not dividing hidden, tap half past the row, short base.
    assert!(
        cuda.dflash_grouped_conv(&x, &dynamic, 8, 0, &base, 32, 5, 2)
            .is_err()
    );
    assert!(
        cuda.dflash_grouped_conv(&x, &dynamic, 8, 6, &base, 32, 16, 2)
            .is_err()
    );
    assert!(
        cuda.dflash_grouped_conv(&x, &dynamic, 8, 0, &base[..40], 32, 16, 2)
            .is_err()
    );
}

fn bf16(value: f32) -> f32 {
    half::bf16::from_f32(value).to_f32()
}

/// Host `CandidateSelector.select` at temperature 0, following the device's
/// pick whenever it scores within `margin` of the host's best (a near tie the
/// two summation orders may break differently). Returns the host top-k per row
/// and the selected path, and the number of near ties followed.
#[allow(clippy::too_many_arguments)]
fn host_select(
    logits: &[f32],
    vocab: usize,
    k: usize,
    projected: &[f32],
    rank: usize,
    predecessor: &[f32],
    successor: &[f32],
    anchor: u32,
    device_path: &[u32],
    margin: f32,
) -> (Vec<u32>, Vec<u32>, usize) {
    let rows = logits.len() / vocab;
    let mut top = Vec::with_capacity(rows * k);
    let mut path = Vec::with_capacity(rows);
    let mut ties = 0;
    let mut previous = anchor as usize;
    for p in 0..rows {
        let row = &logits[p * vocab..(p + 1) * vocab];
        let mut order: Vec<u32> = (0..vocab as u32).collect();
        order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
        let candidates = &order[..k];
        top.extend_from_slice(candidates);
        let h = &projected[p * rank..(p + 1) * rank];
        let scores: Vec<f32> = candidates
            .iter()
            .map(|&candidate| {
                let candidate = candidate as usize;
                let dot: f32 = (0..rank)
                    .map(|r| {
                        bf16(predecessor[previous * rank + r])
                            * h[r]
                            * bf16(successor[candidate * rank + r])
                    })
                    .sum();
                row[candidate] + dot
            })
            .collect();
        let best = (0..k).fold(0, |best, i| if scores[i] > scores[best] { i } else { best });
        let mut pick = candidates[best];
        if let Some(position) = candidates.iter().position(|&c| c == device_path[p])
            && position != best
            && scores[best] - scores[position] <= margin
        {
            ties += 1;
            pick = device_path[p];
        }
        path.push(pick);
        previous = pick as usize;
    }
    (top, path, ties)
}

#[test]
fn candidate_selection_matches_the_reference() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping DFlash2 selector parity: no CUDA device");
        return;
    };
    // (rows, vocab, k, rank): the drafter's block of 8 (7 drafted rows) over a
    // large vocabulary, chunks narrower than k, and a single row.
    for (rows, vocab, k, rank) in [
        (7usize, 50_000usize, 16usize, 256usize),
        (15, 4096, 16, 64),
        (7, 100, 16, 32),
        (1, 40, 32, 16),
        (3, 1000, 1, 8),
    ] {
        let seed = (vocab * 3 + rows) as u32;
        let mut logits = values(rows * vocab, seed, 20.0);
        // Exact ties must go to the smaller token id, and the unary term must
        // not drown the codebook term.
        for p in 0..rows {
            let row = &mut logits[p * vocab..(p + 1) * vocab];
            let peak = row.iter().copied().fold(f32::MIN, f32::max);
            row[vocab - 1] = peak;
            row[vocab / 2] = peak;
            row[p % vocab] = f32::NEG_INFINITY;
        }
        let projected = values(rows * rank, seed + 1, 2.0);
        let predecessor = values(vocab * rank, seed + 2, 1.0);
        let successor = values(vocab * rank, seed + 3, 1.0);
        let anchor = (vocab / 3) as u32;
        let (drafted, candidates) = cuda
            .dflash_select_candidates(
                &logits,
                vocab,
                k,
                &projected,
                rank,
                &predecessor,
                &successor,
                anchor,
            )
            .expect("device selection");
        let (top, path, ties) = host_select(
            &logits,
            vocab,
            k,
            &projected,
            rank,
            &predecessor,
            &successor,
            anchor,
            &drafted,
            1e-3,
        );
        assert_eq!(
            candidates, top,
            "rows {rows} vocab {vocab} k {k}: top-k differs from the host sort"
        );
        assert_eq!(
            drafted, path,
            "rows {rows} vocab {vocab} k {k} rank {rank}: selected path differs"
        );
        assert!(
            ties <= 1,
            "{ties} near ties: the data should separate scores"
        );
    }
}

#[test]
fn malformed_selection_input_is_refused() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping DFlash2 selector refusals: no CUDA device");
        return;
    };
    let logits = values(2 * 64, 1, 1.0);
    let projected = values(2 * 16, 2, 1.0);
    let codebook = values(64 * 16, 3, 1.0);
    // k above 32, k above the vocabulary, anchor outside it.
    assert!(
        cuda.dflash_select_candidates(&logits, 64, 33, &projected, 16, &codebook, &codebook, 0)
            .is_err()
    );
    assert!(
        cuda.dflash_select_candidates(
            &logits[..2 * 8],
            8,
            16,
            &projected,
            16,
            &codebook[..8 * 16],
            &codebook[..8 * 16],
            0
        )
        .is_err()
    );
    assert!(
        cuda.dflash_select_candidates(&logits, 64, 16, &projected, 16, &codebook, &codebook, 64)
            .is_err()
    );
}
