//! Finite differences at legal ternary values, evaluated at one frozen model.
use super::{Example, Model};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Credit {
    // Backprop through integer truncation as if it were the identity (control).
    Ste,
    // Compare endpoints -1 and +1.
    Chord,
    // Compare only adjacent legal trits. At zero take both sides.
    Edge,
    // Keep the integer pre-division output for the *training* squared error.
    RawChord,
    RawEdge,
}

impl Credit {
    fn raw(self) -> bool {
        matches!(self, Self::RawChord | Self::RawEdge)
    }

    // Integer loss differences per trit in units of 2^-11. Raw loss has an extra
    // factor of 8^2. All endpoint differences below are exactly divisible.
    fn slope(self, w: i8, loss: impl Fn(i64) -> i64) -> i64 {
        let (left, right) = match (self, w) {
            (Self::Edge | Self::RawEdge, -1) => (-1, 0),
            (Self::Edge | Self::RawEdge, 1) => (0, 1),
            _ => (-1, 1),
        };
        let units = if self.raw() { 32 } else { 2048 };
        (loss(right - i64::from(w)) - loss(left - i64::from(w))) * (units / (right - left))
    }

    pub(super) fn fill(self, m: &Model, x: &Example, credit: &mut [i64]) {
        assert_eq!((m.input_shift, m.output_shift), (8, 3));
        assert_eq!(m.trits.len(), credit.len());
        let (a, raw) = m.forward_raw(x);
        let split = m.inputs * m.hidden;
        let (first, second) = m.trits.split_at(split);
        let loss = |k: usize, change: i64| {
            let v = raw.output[k] + change;
            let t = if k == x.label { 256 } else { 0 };
            let e = if self.raw() { v - 8 * t } else { v / 8 - t };
            e * e
        };
        let err = |k: usize| a.output[k] - if k == x.label { 256 } else { 0 };
        for (j, (row, weights)) in credit[..split]
            .chunks_exact_mut(m.inputs)
            .zip(first.chunks_exact(m.inputs))
            .enumerate()
        {
            if self == Self::Ste {
                let delta: i64 = if a.hidden[j] == 0 {
                    0
                } else {
                    (0..m.outputs)
                        .map(|k| 2 * err(k) * i64::from(second[k * m.hidden + j]))
                        .sum()
                };
                for (dst, &pixel) in row.iter_mut().zip(&x.pixels) {
                    *dst = delta * i64::from(pixel);
                }
                continue;
            }
            if raw.hidden[j] + 510 < 256 {
                row.fill(0);
                continue;
            }
            // |delta_w| <= 2 and pixel <= 255. Truncation and ReLU therefore
            // change h by at most 2. The table is shared by all 784 inputs.
            let table: [i64; 5] = std::array::from_fn(|i| {
                let dh = i as i64 - 2;
                (0..m.outputs)
                    .map(|k| loss(k, dh * i64::from(second[k * m.hidden + j])))
                    .sum()
            });
            for ((dst, &w), &pixel) in row.iter_mut().zip(weights).zip(&x.pixels) {
                *dst = self.slope(w, |dw| {
                    let next = ((raw.hidden[j] + dw * i64::from(pixel)) / 256).max(0);
                    table[(2 + next - a.hidden[j]) as usize]
                });
            }
        }
        for (k, row) in credit[split..].chunks_exact_mut(m.hidden).enumerate() {
            for (j, (dst, &h)) in row.iter_mut().zip(&a.hidden).enumerate() {
                *dst = if self == Self::Ste {
                    512 * err(k) * h
                } else {
                    self.slope(second[k * m.hidden + j], |dw| loss(k, dw * h))
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::Rng;

    #[test]
    fn every_finite_difference_matches_independent_full_forwards() {
        let mut rng = Rng(127);
        for _ in 0..80 {
            let mut m = Model::new(19, 5, 3, &mut rng);
            let x = Example {
                pixels: (0..19).map(|_| rng.below(256) as u8).collect(),
                label: rng.below(3) as usize,
            };
            let mut g = vec![0; m.trits.len()];
            let a = m.forward(&x);
            Credit::Ste.fill(&m, &x, &mut g);
            for (i, &v) in g.iter().enumerate() {
                assert_eq!(i128::from(v), m.sensitivity(&x, &a, i, 11));
            }
            for rule in [
                Credit::Chord,
                Credit::Edge,
                Credit::RawChord,
                Credit::RawEdge,
            ] {
                rule.fill(&m, &x, &mut g);
                for (i, &v) in g.iter().enumerate() {
                    let old = m.trits[i];
                    let [lo, hi] = match rule {
                        Credit::Edge | Credit::RawEdge => [(old - 1).max(-1), (old + 1).min(1)],
                        _ => [-1, 1],
                    };
                    let [l, h] = [lo, hi].map(|w| {
                        m.trits[i] = w;
                        if !rule.raw() {
                            return m.loss(&x) * 2048;
                        }
                        let a = m.forward(&x);
                        m.trits[m.inputs * m.hidden..]
                            .chunks_exact(m.hidden)
                            .enumerate()
                            .map(|(k, row)| {
                                let out: i128 = row
                                    .iter()
                                    .zip(&a.hidden)
                                    .map(|(&t, &h)| i128::from(t) * i128::from(h))
                                    .sum();
                                (out - if k == x.label { 2048 } else { 0 }).pow(2) * 32
                            })
                            .sum()
                    });
                    m.trits[i] = old;
                    assert_eq!(i128::from(v) * i128::from(hi - lo), h - l);
                }
            }
        }
    }
}
