//! Fused finite changes for integer logits. Keep the exact adjacent-loss
//! signal of RawEdge while using only sparse pixel scratch and row moments.
use super::state::trit;
use super::{Example, Model, Stats};

#[derive(Debug)]
pub(super) enum Storage {
    Exact(Vec<i32>),
    Linear(Vec<i16>, u32),
    Tapered(Vec<i16>, u32),
}

#[derive(Debug)]
pub(super) struct Stream {
    pub(super) storage: Storage,
    pub(super) shift: u32,
    pixels: Vec<(u16, u8)>,
    adjacent: bool,
    adaptive: bool,
    bump: u32,
    pub(super) adjustments: u64,
}

// The first 4096 magnitudes are exact. Subsequent groups of 2048 codes
// double their spacing. A carry out of the mantissa rounds to the first
// number in the next bin. The sign is stored separately from the magnitude.
fn encode(v: i64) -> i16 {
    let a = v.unsigned_abs();
    let e = (a.max(1).ilog2()).saturating_sub(11);
    let y = if e == 0 { a } else { (a + (1 << (e - 1))) >> e };
    ((y + u64::from(e) * 2048).min(32767) as i16) * v.signum() as i16
}
fn decode(c: i16) -> i64 {
    let v = i64::from(c).abs();
    let e = (v / 2048 - 1).max(0);
    ((v - e * 2048) << e) * i64::from(c.signum())
}

impl Stream {
    pub(super) fn new(name: &str, shift: u32, m: &Model) -> Option<Self> {
        let storage = match name {
            "stream" | "adjacent" | "adaptive" => {
                Storage::Exact(m.trits.iter().map(|&w| i32::from(w) << 16).collect())
            }
            "linear9" | "linear11" => {
                let q = if name == "linear9" { 9 } else { 11 };
                Storage::Linear(m.trits.iter().map(|&w| i16::from(w) << q).collect(), q)
            }
            "taper11" | "taper15" => {
                let q = if name == "taper11" { 11 } else { 15 };
                Storage::Tapered(
                    m.trits.iter().map(|&w| encode(i64::from(w) << q)).collect(),
                    q,
                )
            }
            _ => return None,
        };
        Some(Self {
            storage,
            shift,
            pixels: Vec::with_capacity(m.inputs),
            adjacent: name == "adjacent",
            adaptive: name == "adaptive",
            bump: 0,
            adjustments: 0,
        })
    }
    pub(super) fn scratch_bytes(&self) -> usize {
        self.pixels.capacity() * std::mem::size_of::<(u16, u8)>()
    }
    pub(super) fn bytes(&self) -> usize {
        match &self.storage {
            Storage::Exact(a) => 4 * a.len(),
            Storage::Linear(a, _) | Storage::Tapered(a, _) => 2 * a.len(),
        }
    }
    pub(super) fn step(&mut self, m: &mut Model, x: &Example, stats: &mut Stats) {
        self.pixels.clear();
        self.pixels.extend(
            x.pixels
                .iter()
                .enumerate()
                .filter(|&(_, p)| *p != 0)
                .map(|(i, &v)| (i as u16, v)),
        );
        let before = stats.changes;
        let shift = self.shift + self.bump;
        let adjacent = self.adjacent;
        let pixels = &self.pixels;
        match &mut self.storage {
            Storage::Exact(a) => visit(m, x, pixels, |i, w, g| {
                let v = update(w, g, i64::from(a[i]), 16, shift, adjacent, stats, i);
                a[i] = v as i32;
            }),
            Storage::Linear(a, q) => visit(m, x, pixels, |i, w, g| {
                let v = update(w, g, i64::from(a[i]), *q, shift, false, stats, i);
                let c = v.clamp(-32767, 32767);
                stats.saturated += u64::from(c != v);
                a[i] = c as i16;
            }),
            Storage::Tapered(a, q) => visit(m, x, pixels, |i, w, g| {
                let prev = a[i];
                let v = update(w, g, decode(prev), *q, shift, false, stats, i);
                stats.saturated += u64::from(v.abs() > decode(i16::MAX));
                a[i] = encode(v);
                stats.lost_tail += u64::from(prev == a[i] && v != decode(prev));
                // Clamp an in-cell round-up to the last representable code
                // below the threshold. A zero input must never flip a trit.
                if *w == 0 && trit(decode(a[i]), 1 << *q) != 0 {
                    a[i] -= a[i].signum();
                }
                debug_assert_eq!(*w, trit(decode(a[i]), 1 << *q));
            }),
        }
        if self.adaptive {
            // Pulse-rate feedback only affects the next example.
            let count = stats.changes - before;
            let next = if count > 64 {
                (self.bump + 1).min(3)
            } else if count < 8 {
                self.bump.saturating_sub(1)
            } else {
                self.bump
            };
            self.adjustments += u64::from(next != self.bump);
            self.bump = next;
        }
        m.version += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn update(
    w: &mut i8,
    g: i64,
    old: i64,
    q: u32,
    shift: u32,
    adjacent: bool,
    stats: &mut Stats,
    i: usize,
) -> i64 {
    debug_assert_ne!(g, 0);
    stats.nonzero += 1;
    let units = 1i64 << q;
    let bits = shift + 16 - q;
    let step = if q == 16 {
        g >> bits
    } else {
        (g + (1i64 << (bits - 1))) >> bits
    };
    stats.underflow += u64::from(step == 0);
    let raw = old - step;
    let mut v = raw.clamp(-i64::from(i32::MAX), i64::from(i32::MAX));
    stats.saturated += u64::from(raw != v);
    let mut t = trit(v, units);
    if adjacent && t * *w == -1 {
        t = 0;
        v = v.clamp(-units / 2 + 1, units / 2 - 1);
    }
    if t != *w {
        let center = i64::from(t) * units;
        v = center + (v - center) / 2;
        stats.change(i, w, t);
    }
    v
}

// Each pixel can cross at most one bin per adjacent change. With
// a fixed second layer the loss change is dh * (2*A + dh*B).
fn visit(
    m: &mut Model,
    x: &Example,
    pixels: &[(u16, u8)],
    mut apply: impl FnMut(usize, &mut i8, i64),
) {
    assert_eq!((m.input_shift, m.output_shift), (8, 3));
    let (a, raw) = m.forward_raw(x);
    let split = m.inputs * m.hidden;
    let (first, second) = m.trits.split_at_mut(split);
    let error = |k: usize| raw.output[k] - if k == x.label { 2048 } else { 0 };
    for (j, row) in first.chunks_exact_mut(m.inputs).enumerate() {
        let h = a.hidden[j];
        let r = raw.hidden[j] - 256 * h;
        if r <= 0 && h == 0 {
            continue;
        }
        let mut linear = 0;
        let mut square = 0;
        for k in 0..m.outputs {
            let v = i64::from(second[k * m.hidden + j]);
            linear += 2 * error(k) * v;
            square += v * v;
        }
        let up = (linear + square) * 32;
        let down = (linear - square) * 32;
        for &(col, v) in pixels {
            let i = usize::from(col);
            let w = &mut row[i];
            let rise = if *w < 1 && r + i64::from(v) >= 256 {
                up
            } else {
                0
            };
            let fall = if *w > -1 && h > 0 && r < i64::from(v) {
                down
            } else {
                0
            };
            let g = (rise + fall) >> u32::from(*w == 0);
            if g != 0 {
                apply(j * m.inputs + i, w, g);
            }
        }
    }
    // Finish after all reads of the old output weights. The original
    // activations and sums still define the entire output-layer signal.
    for (k, row) in second.chunks_exact_mut(m.hidden).enumerate() {
        for (j, (w, &h)) in row.iter_mut().zip(&a.hidden).enumerate() {
            let g = (2 * error(k) - i64::from(*w) * h) * h * 32;
            if g != 0 {
                apply(split + k * m.hidden + j, w, g);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Credit, Optimizer, Rng};
    #[test]
    fn tapered_code_is_monotone_and_roundtrips() {
        for c in -32767i16..=32767 {
            let v = decode(c);
            assert_eq!(encode(v), c);
            if c < 32767 {
                assert!(v < decode(c + 1));
            }
        }
    }
    #[test]
    fn streamed_updates_match_full_finite_recomputation() {
        let mut rng = Rng(61);
        let mut m = Model::new(48, 13, 6, &mut rng);
        let mut other = m.clone();
        let mut stream = Stream::new("stream", 4, &m).unwrap();
        let (_, mut baseline) = Optimizer::new("raw-edge/half", 4, &mut other, 61).unwrap();
        let mut g = vec![0; m.trits.len()];
        let mut a = Stats::new(g.len());
        let mut b = Stats::new(g.len());
        for _ in 0..400 {
            let x = Example {
                pixels: (0..m.inputs).map(|_| rng.below(256) as u8).collect(),
                label: rng.below(6) as usize,
            };
            Credit::RawEdge.fill(&other, &x, &mut g);
            baseline.update(&mut other, &g, &mut a);
            stream.step(&mut m, &x, &mut b);
            assert_eq!(m, other);
            let (Storage::Exact(lhs), Optimizer::Carry { bank: rhs, .. }) =
                (&stream.storage, &baseline)
            else {
                unreachable!()
            };
            assert_eq!(lhs, rhs);
            assert_eq!(a, b);
        }
        assert!(a.changes > 0 && a.nonzero > 0);
    }
}
