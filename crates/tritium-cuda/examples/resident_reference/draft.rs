use super::{Case, attention, norm, rope, sigmoid};
use anyhow::{Result, bail};
use half::f16;

pub(super) fn evaluate(c: &mut Case, op: &str) -> Result<()> {
    match op {
        "split_act" => {
            let (m, k) = (c.n(2), c.n(3));
            c.fields[1].fill(0.);
            for i in 0..m * k {
                c.fields[1][stage(i)] = c.data(0)[i];
            }
        }
        "w4_block16" | "w4_block64" => projection(c, true),
        "w8_rows16" | "w8_rows64" => projection(c, false),
        "reduce" => {
            let (n, m, splits, stride) = (c.n(2), c.n(3), c.n(4), c.n(5));
            for row in 0..m {
                for col in 0..n {
                    c.fields[1][row * stride + col] = (0..splits)
                        .map(|s| c.data(0)[(s * m + row) * n + col])
                        .sum();
                }
            }
        }
        "concat_features" => {
            let (layers, rows, width, stride) = (c.n(2), c.n(3), c.n(4), c.n(5));
            for row in 0..rows {
                for layer in 0..layers {
                    for j in 0..width {
                        c.fields[1][(row * layers + layer) * width + j] =
                            c.data(0)[(layer * stride + row) * width + j];
                    }
                }
            }
        }
        "norm_rope" => {
            let (stride, start, output, pos, eps, val) =
                (c.n(1), c.n(2), c.n(6), c.n(7), c.f(8), c.n(10));
            for row in 0..c.y {
                for h in 0..c.x {
                    let input = row * stride + h * 128;
                    let dest = row * output + h * 128;
                    let mut x = c.data(0)[input + start..input + start + 128].to_vec();
                    let factor = norm(&x, eps);
                    for (v, w) in x.iter_mut().zip(c.data(3)) {
                        *v *= w / factor;
                    }
                    rope(&mut x, c.data(4), pos + row);
                    c.fields[5][dest..dest + 128].copy_from_slice(&x);
                    if !c.data(9).is_empty() {
                        let v = c.data(0)[input + val..input + val + 128].to_vec();
                        c.fields[9][dest..dest + 128].copy_from_slice(&v);
                    }
                }
            }
        }
        "attention" => {
            let (past, rows, causal, window) = (c.n(4), c.n(5), c.n(6) != 0, c.n(7));
            let spans = (0..rows)
                .map(|i| {
                    let limit = past + i + 1;
                    let start = if window == 0 {
                        0
                    } else {
                        limit.saturating_sub(window)
                    };
                    start..if causal { limit } else { past + rows }
                })
                .collect::<Vec<_>>();
            attention(c, 128, c.n(9), c.f(10), &spans);
        }
        "swiglu_fused" => {
            let width = c.n(2);
            for row in 0..c.n(3) {
                for j in 0..width {
                    let i = row * 2 * width + j;
                    let gate = c.data(0)[i];
                    c.fields[1][row * width + j] = gate * sigmoid(gate) * c.data(0)[i + width];
                }
            }
        }
        "grouped_conv" => {
            let (stride, offset, rows, width, group, taps) =
                (c.n(2), c.n(3), c.n(6), c.n(7), c.n(8), c.n(9));
            for i in 0..rows {
                for j in 0..width {
                    let sum = (0..taps.min(i + 1))
                        .map(|tap| {
                            let w = c.data(4)[tap * width + j]
                                + c.data(1)
                                    [i * stride + offset + tap * (width / group) + j / group];
                            w * c.data(0)[(i - tap) * width + j]
                        })
                        .sum();
                    c.fields[5][i * width + j] = sum;
                }
            }
        }
        "topk" => topk(c),
        "select_path" => select(c),
        _ => bail!("unknown draft kernel {op}"),
    }
    Ok(())
}

// In each 64-column group the staging kernel transposes a 4x4 matrix of
// four-element vectors. Address it from the original (dense) column number.
fn stage(i: usize) -> usize {
    let lane = i / 4;
    ((lane / 16) * 16 + (lane % 4) * 4 + (lane / 4) % 4) * 4 + i % 4
}

fn nibble(bytes: &[f64], i: usize) -> f64 {
    // Eight consecutive columns per word, even then odd in the low/high halves.
    let lane = (i % 2) * 4 + (i % 8) / 2;
    let packed = bytes[(i / 8) * 4 + lane / 2] as u8;
    f64::from((packed >> (4 * (lane % 2))) & 15) - 8.
}

fn projection(c: &mut Case, four: bool) {
    let shape = if four { 5 } else { 4 };
    let (n, k, m, stride) = (c.n(shape), c.n(shape + 1), c.n(shape + 2), c.n(shape + 3));
    for split in 0..c.y {
        let first = k / 256 * split / c.y * 256;
        let last = if split + 1 == c.y {
            k
        } else {
            k / 256 * (split + 1) / c.y * 256
        };
        for r in 0..n {
            let row = (first..last)
                .map(|column| {
                    let i = r * k + column;
                    if four {
                        f16::from_f64(nibble(c.data(0), i) * c.data(1)[i / 64]).to_f64()
                    } else {
                        c.data(0)[i]
                    }
                })
                .collect::<Vec<_>>();
            for token in 0..m {
                let value = row
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * c.data(2)[token * k + stage(first + j)])
                    .sum::<f64>();
                if c.y == 1 {
                    c.fields[3][token * stride + r] =
                        if four { value } else { value * c.data(1)[r] };
                } else {
                    c.fields[4][(split * m + token) * n + r] = value;
                }
            }
        }
    }
}

fn topk(c: &mut Case) {
    let (len, stride, chunk, k) = (c.n(2), c.n(3), c.n(4), c.n(5));
    for row in 0..c.y {
        for block in 0..c.x {
            let mut keys = (block * chunk..len.min((block + 1) * chunk))
                .map(|j| {
                    let i = row * stride + j;
                    let id = if c.data(1).is_empty() {
                        j as u32
                    } else {
                        c.data(1)[i] as u32
                    };
                    (c.data(0)[i], id)
                })
                .filter(|(_, id)| *id != u32::MAX)
                .collect::<Vec<_>>();
            keys.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            for (j, &(score, id)) in keys[..k].iter().enumerate() {
                let i = (row * c.x + block) * k + j;
                c.fields[6][i] = score;
                c.fields[7][i] = f64::from(id);
            }
        }
    }
}

fn select(c: &mut Case) {
    let (stride, mut prev, rows, k, rank) = (c.n(3), c.n(6), c.n(8), c.n(9), c.n(10));
    for row in 0..rows {
        let mut winner = None;
        let mut best = f64::NEG_INFINITY;
        for i in row * k..(row + 1) * k {
            let id = c.data(1)[i] as usize;
            if id == u32::MAX as usize {
                continue;
            }
            let score = c.data(0)[i]
                + (0..rank)
                    .map(|j| {
                        c.data(4)[prev * rank + j]
                            * c.data(5)[id * rank + j]
                            * c.data(2)[row * stride + j]
                    })
                    .sum::<f64>();
            if score > best {
                winner = Some(id);
                best = score;
            }
        }
        prev = winner.unwrap();
        c.fields[7][row] = prev as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inverse_staging_and_column_pairs() {
        let bytes = [0x31 as f64, 0x75 as f64, 0x42 as f64, 0x86 as f64];
        for i in 0..8 {
            assert_eq!(nibble(&bytes, i), i as f64 - 7.);
        }
        for i in 0..1024 {
            assert_eq!(stage(stage(i)), i);
        }
        assert_eq!(stage(4), 16);
        assert_eq!(stage(31), 55);
    }

    #[test]
    fn last_column_survives_every_split() {
        for width in (64..=1280).step_by(64) {
            for splits in 1..=(width / 256).max(1) {
                let mut act = vec![0.; width];
                act[stage(width - 1)] = 2.;
                let mut case = Case {
                    x: 1,
                    y: splits,
                    threads: 256,
                    outputs: vec![],
                    fields: vec![
                        vec![153.; width / 2],
                        vec![0.25; width / 64],
                        act,
                        vec![0.],
                        vec![0.; splits],
                        vec![1.],
                        vec![width as f64],
                        vec![1.],
                        vec![1.],
                    ],
                };
                projection(&mut case, true);
                assert_eq!(case.data(3)[0] + case.data(4).iter().sum::<f64>(), 0.5);
            }
        }
    }
}
