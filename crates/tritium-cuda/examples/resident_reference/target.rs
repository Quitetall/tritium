use super::{Case, attention, norm, rope, sigmoid};
use anyhow::{Result, bail};

pub(super) fn evaluate(c: &mut Case, op: &str) -> Result<()> {
    match op {
        "attention" | "attention_rows" => {
            let spans = (0..c.y)
                .map(|r| 0..c.data(4)[4 * r] as usize + 1)
                .collect::<Vec<_>>();
            attention(c, c.n(7), c.n(6), c.f(8), &spans);
        }
        "attn_prep" | "attn_prep_rows" => prepare(c),
        "sigmoid_mul" => {
            for i in 0..c.n(2) {
                c.fields[0][i] *= sigmoid(c.data(1)[i]);
            }
        }
        "swiglu" => {
            for i in 0..c.n(3) {
                let gate = c.data(0)[i];
                c.fields[2][i] = gate * sigmoid(gate) * c.data(1)[i];
            }
        }
        "add_rmsnorm" => {
            let width = c.n(4);
            for row in 0..c.x {
                let range = row * width..(row + 1) * width;
                if c.n(6) != 0 {
                    for j in range.clone() {
                        c.fields[0][j] += c.data(1)[j];
                    }
                }
                let factor = norm(&c.data(0)[range.clone()], c.f(5));
                for (j, i) in range.enumerate() {
                    c.fields[3][i] = c.data(0)[i] * (c.data(2)[j] + c.f(7)) / factor;
                }
            }
        }
        "deltanet_conv" | "deltanet_conv_rows" => {
            let (width, taps) = (c.n(4), c.n(5));
            let rows = c.data(0).len() / width;
            let mut state = c.data(1).to_vec();
            for (j, q) in state.chunks_exact_mut(taps).enumerate() {
                for row in 0..rows {
                    let i = row * width + j;
                    q.rotate_left(1);
                    q[taps - 1] = c.data(0)[i];
                    let val = q
                        .iter()
                        .zip(&c.data(2)[j * taps..])
                        .map(|(x, w)| x * w)
                        .sum::<f64>();
                    c.fields[3][i] = val * sigmoid(val);
                }
            }
            if op == "deltanet_conv" || c.n(7) != 0 {
                c.fields[1] = state;
            }
        }
        "deltanet_prep" | "deltanet_prep_rows" => {
            let (keys, values, d) = (c.n(9), c.n(10), c.n(11));
            let width = c.data(0).len() / c.y;
            for row in 0..c.y {
                for j in 0..values {
                    let i = row * values + j;
                    let x = c.data(2)[i] + c.data(4)[j];
                    let dt = if x > 20. { x } else { x.exp().ln_1p() };
                    c.fields[7][i] = sigmoid(c.data(1)[i]);
                    c.fields[8][i] = (-c.data(3)[j].exp() * dt).exp();
                }
                for head in 0..keys {
                    for (offset, dst, mul) in [(0, 6, c.f(12)), (keys * d, 5, 1.)] {
                        let start = row * width + offset + head * d;
                        let len = (c.data(0)[start..start + d]
                            .iter()
                            .map(|a| a * a)
                            .sum::<f64>()
                            + c.f(13))
                        .sqrt();
                        for j in 0..d {
                            c.fields[dst][(row * keys + head) * d + j] =
                                mul * c.data(0)[start + j] / len;
                        }
                    }
                }
            }
        }
        "gated_rmsnorm" | "gated_rmsnorm_rows" => {
            let dim = c.n(4);
            for offset in (0..c.data(0).len()).step_by(dim) {
                let rms = norm(&c.data(0)[offset..offset + dim], c.f(5));
                for j in 0..dim {
                    let i = offset + j;
                    let gate = c.data(1)[i];
                    c.fields[3][i] = gate * sigmoid(gate) * c.data(0)[i] * c.data(2)[j] / rms;
                }
            }
        }
        "dense_gemv_rows" => {
            let k = c.n(4);
            for token in 0..c.y {
                for row in 0..c.x {
                    c.fields[2][token * c.x + row] = c.data(0)[row * k..(row + 1) * k]
                        .iter()
                        .zip(&c.data(1)[token * k..])
                        .map(|(a, b)| a * b)
                        .sum();
                }
            }
        }
        "signed_fwht_rows" => hadamard(c),
        "argmax_partial" => {
            let cols = c.n(1);
            for row in 0..c.y {
                for part in 0..c.x {
                    let (v, i) = argmax(
                        (0..cols)
                            .filter(|i| i / c.threads % c.x == part)
                            .map(|i| (c.data(0)[row * cols + i], i as i32)),
                    );
                    c.fields[2][row * c.x + part] = v;
                    c.fields[3][row * c.x + part] = f64::from(i);
                }
            }
        }
        "argmax_final" => {
            for row in 0..c.x {
                let k = c.n(2);
                let (_, id) =
                    argmax((row * k..(row + 1) * k).map(|i| (c.data(0)[i], c.data(1)[i] as i32)));
                c.fields[3][row] = f64::from(id.max(0));
            }
        }
        _ => bail!("unknown target kernel {op}"),
    }
    Ok(())
}

fn argmax(pairs: impl Iterator<Item = (f64, i32)>) -> (f64, i32) {
    pairs
        .filter(|(x, i)| !x.is_nan() && *i >= 0)
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)))
        .unwrap_or((f64::NEG_INFINITY, -1))
}

fn prepare(c: &mut Case) {
    let (heads, kv, d, rot) = (c.n(11), c.n(12), c.n(13), c.n(14));
    for row in 0..c.y {
        let pos = c.data(10)[row * 4] as usize;
        for h in 0..heads + kv {
            let (mut v, dest, offset, weight) = if h < heads {
                let start = (row * heads + h) * d;
                let gate = c.data(0)[start * 2 + d..start * 2 + 2 * d].to_vec();
                c.fields[7][start..start + d].copy_from_slice(&gate);
                (c.data(0)[start * 2..start * 2 + d].to_vec(), 6, start, 3)
            } else {
                let start = (row * kv + h - heads) * d;
                let offset = (pos * kv + h - heads) * d;
                let value = c.data(2)[start..start + d].to_vec();
                c.fields[9][offset..offset + d].copy_from_slice(&value);
                (c.data(1)[start..start + d].to_vec(), 8, offset, 4)
            };
            let factor = norm(&v, c.f(15));
            for (x, w) in v.iter_mut().zip(c.data(weight)) {
                *x *= (1. + w) / factor;
            }
            rope(&mut v, &c.data(5)[..rot / 2], pos);
            c.fields[dest][offset..offset + d].copy_from_slice(&v);
        }
    }
}

// Dense signed Hadamard matrix from parity of the binary inner product.
fn hadamard(c: &mut Case) {
    let (width, block, scale, inverse) = (c.n(3), c.n(4), c.f(5), c.n(6) != 0);
    for start in (0..c.data(0).len()).step_by(block) {
        let signs = c.fields[2][start % width..start % width + block].to_vec();
        let sign = |i| {
            if signs[i] < 0. { -1. } else { 1. }
        };
        for i in 0..block {
            let v = (0..block)
                .map(|j| {
                    let parity = if (i & j).count_ones() % 2 == 0 {
                        1.
                    } else {
                        -1.
                    };
                    c.fields[0][start + j] * parity * if inverse { sign(i) } else { sign(j) }
                })
                .sum::<f64>();
            c.fields[1][start + i] = v * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn last_max_ignores_missing_ids_and_nan() {
        assert_eq!(
            argmax([(9., -1), (3., 4), (f64::NAN, 6), (3., 5)].into_iter()),
            (3., 5)
        );
    }

    #[test]
    fn convolution_preview_preserves_history() {
        let mut c = Case {
            x: 1,
            y: 1,
            threads: 1,
            outputs: vec![],
            fields: vec![
                vec![2., 3.],
                vec![0., 1.],
                vec![1., 2.],
                vec![0.; 2],
                vec![1.],
                vec![2.],
                vec![2.],
                vec![0.],
            ],
        };
        evaluate(&mut c, "deltanet_conv_rows").unwrap();
        assert_eq!(c.data(1), [0., 1.]);
        assert_eq!(c.data(3), [5. * sigmoid(5.), 8. * sigmoid(8.)]);
        c.fields[7][0] = 1.;
        evaluate(&mut c, "deltanet_conv_rows").unwrap();
        assert_eq!(c.data(1), [2., 3.]);
    }
}
