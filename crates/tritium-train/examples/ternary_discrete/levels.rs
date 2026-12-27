//! Validate the same pair of deployed ternary planes with 16 bits per edge.
//! This is a research fixture. It has no dependency on TOPT or Tape.
use super::{
    Example, Model, Rng, Stats,
    bank::{self, COUNT, HIDDEN, INPUTS, OUTPUTS, SPLIT},
    model, training_index,
};
use serde_json::{Value, json};
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[path = "locked.rs"]
mod locked;
pub(super) use locked::run as locked_run;

const LIMIT: i32 = 4;
const THRESHOLD: i64 = 64;

fn digits(q: i32) -> [i8; 2] {
    let coarse = (q + 1).div_euclid(3);
    [coarse as i8, (q - 3 * coarse) as i8]
}

// Both benefits use the raw squared loss, before output division.
// Illegal directions have no update. Neither calculation mutates the model.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Benefit {
    up: i64,
    down: i64,
}
impl Benefit {
    fn hidden(raw: i32, x: i32, linear: i64, square: i64) -> Self {
        let h = bank::activation(raw);
        let gain = |d: i32| {
            let dh = i64::from(bank::activation(raw + d) - h);
            -dh * (linear + square * dh)
        };
        Self {
            up: gain(x),
            down: gain(-x),
        }
    }
    fn output(h: i32, error: i32) -> Self {
        let x = i64::from(h);
        let e = 2 * i64::from(error);
        Self {
            up: -x * (e + x),
            down: x * (e - x),
        }
    }
    // Across all sums in a nonnegative bin exactly x of 768 remainders
    // cross the upper boundary. Only a positive bin can move down.
    fn bin(raw: i32, x: i32, linear: i64, square: i64) -> Self {
        debug_assert!((0..=255).contains(&x));
        let x = i64::from(x);
        Self {
            up: if raw >= 0 {
                x * (-linear - square) / 768
            } else {
                0
            },
            down: if raw >= 768 {
                x * (linear - square) / 768
            } else {
                0
            },
        }
    }
    fn slope(self, q: i32) -> i64 {
        let twice = match q {
            -4 => -2 * self.up,
            4 => 2 * self.down,
            _ => self.down - self.up,
        };
        twice * 16 / 9
    }
}

// Score the nearest reachable change in hidden activation in each direction.
// Distance zero means the bin cannot change within the legal search radius.
// A pixel is at most 255, so the first crossing changes h by exactly one.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Crossing {
    distance: usize,
    credit: i64,
}

fn crossings(raw: i32, x: i32, level: i32, radius: i32, linear: i64, square: i64) -> [Crossing; 2] {
    debug_assert!((1..=255).contains(&x));
    let h = bank::activation(raw);
    let probe = |gap: i32, room: i32, gain: i64| {
        if gap > x * room.min(radius) {
            return Crossing::default();
        }
        let d = (gap + x - 1) / x;
        Crossing {
            distance: d as usize,
            credit: gain / i64::from(d),
        }
    };
    let up = probe((h + 1) * 768 - raw, LIMIT - level, -linear - square);
    let down = if h == 0 {
        Crossing::default()
    } else {
        // Strictly below h * 768. Equality stays in the same bin.
        probe(raw - h * 768 + 1, level + LIMIT, linear - square)
    };
    [up, down]
}

#[derive(Default)]
struct ProbeStats {
    reachable: [u64; 8],
    positive: [u64; 8],
    negative: [u64; 8],
    retained: [u64; 8],
    triggered: [u64; 8],
}
impl ProbeStats {
    fn record(&mut self, probes: [Crossing; 2], shift: u32, diff: i32) {
        for (item, dir) in probes.into_iter().zip([1, -1]) {
            let Some(i) = item.distance.checked_sub(1) else {
                continue;
            };
            self.reachable[i] += 1;
            self.positive[i] += u64::from(item.credit > 0);
            self.negative[i] += u64::from(item.credit < 0);
            self.retained[i] += u64::from(pair_delta(item.credit, shift) > 0);
            self.triggered[i] += u64::from(diff == dir);
        }
    }
    fn report(&self) -> Value {
        json!({
            "reachable": self.reachable, "positive": self.positive,
            "negative": self.negative, "retained": self.retained, "triggered": self.triggered
        })
    }
}

#[inline]
fn pair_delta(signal: i64, shift: u32) -> i64 {
    let s = shift + 5;
    (signal.abs() * 32 / 9 + (1_i64 << (s - 1))) >> s
}

#[derive(Default)]
struct Counters {
    seeded: u64,
    excess_kept: u64,
    signals: u64,
    rounded: u64,
    clamps: u64,
    transitions: u64,
    hidden_transitions: u64,
    skips: u64,
    distance: u64,
    both: u64,
    plus: u64,
    minus: u64,
    opposed: u64,
    planes: [Stats; 2],
    numerator: Stats,
    probes: ProbeStats,
}
impl Counters {
    fn new() -> Self {
        Self {
            planes: [Stats::new(COUNT), Stats::new(COUNT)],
            numerator: Stats::new(COUNT),
            ..Self::default()
        }
    }
    fn moved(&mut self, i: usize, old: i32, new: i32) {
        if old == new {
            return;
        }
        self.transitions += 1;
        let mut previous = old as i8;
        self.numerator.change(i, &mut previous, new as i8);
        self.hidden_transitions += u64::from(i < SPLIT);
        self.skips += u64::from(old.abs_diff(new) > 1);
        self.distance += u64::from(old.abs_diff(new));
        self.plus += u64::from(new > old);
        self.minus += u64::from(new < old);
        let mut before = digits(old);
        let after = digits(new);
        self.both += u64::from(before[0] != after[0] && before[1] != after[1]);
        for ((state, v), nv) in self.planes.iter_mut().zip(&mut before).zip(after) {
            state.change(i, v, nv);
        }
    }
    fn summary(&self) -> Value {
        let [a, b] = &self.planes;
        json!({"signals":self.signals,"rounded":self.rounded,"clamps":self.clamps,
            "hidden_transitions":self.hidden_transitions,
            "output_transitions":self.transitions - self.hidden_transitions,
            "transitions":self.transitions,"skips":self.skips,"distance":self.distance,
            "both":self.both,"plus":self.plus,"minus":self.minus,"opposed":self.opposed,
            "coarse_changes":a.changes,"fine_changes":b.changes,
            "coarse_reversals":a.reversals,"fine_reversals":b.reversals,
            "coarse_jumps":a.jumps,"fine_jumps":b.jumps})
    }
}

trait Rule {
    const STE: bool = false;
    const RADIUS: i32 = 0;
    const BIN: bool = false;
    const KEEP: bool = false;
    fn initial(q: i32) -> u16;
    fn valid(word: u16) -> bool;
    fn level(word: u16) -> i32;
    fn apply(word: u16, benefit: Benefit, ste: i64, shift: u32, stats: &mut Counters) -> u16;
}

// This control still has an integer latent. Neighbor credit and STE
// use the same 512-unit cell, 16-bit saturation and half retention.
struct Carry<const STE: bool>;
impl<const STE: bool> Rule for Carry<STE> {
    const STE: bool = STE;
    fn initial(q: i32) -> u16 {
        (q * 512) as u16
    }
    fn valid(word: u16) -> bool {
        word != i16::MIN as u16
    }
    #[inline]
    fn level(word: u16) -> i32 {
        let v = i32::from(word as i16);
        ((v.abs() + 256) >> 9).min(LIMIT) * v.signum()
    }
    #[inline]
    fn apply(word: u16, benefit: Benefit, ste: i64, shift: u32, stats: &mut Counters) -> u16 {
        let old = Self::level(word);
        let credit = if STE { ste } else { benefit.slope(old) };
        if credit == 0 {
            return word;
        }
        stats.signals += 1;
        let s = shift + 7;
        let step = (credit + (1_i64 << (s - 1))) >> s;
        stats.rounded += u64::from(step == 0);
        let raw = i64::from(word as i16) - step;
        let clipped = raw.clamp(-32767, 32767);
        stats.clamps += u64::from(raw != clipped);
        let next = Self::level(clipped as u16);
        let center = i64::from(next) * 512;
        if old == next {
            clipped as u16
        } else {
            (center + (clipped - center) / 2) as u16
        }
    }
}

// Four bits select a deployed numerator. The two six-bit counters
// contain pending benefits only for legal transitions from that level.
// There is no latent weight. Losing evidence cannot move the level.
// Decay is in informative events, not elapsed training examples.
struct Pair<
    const DECAY: bool,
    const COMPETE: bool,
    const RADIUS: i32 = 0,
    const KEEP: bool = false,
    const BIN: bool = false,
>;
impl<const DECAY: bool, const COMPETE: bool, const RADIUS: i32, const KEEP: bool, const BIN: bool>
    Rule for Pair<DECAY, COMPETE, RADIUS, KEEP, BIN>
{
    const RADIUS: i32 = RADIUS;
    const KEEP: bool = KEEP;
    const BIN: bool = BIN;
    fn initial(q: i32) -> u16 {
        (q + 4) as u16
    }
    fn valid(word: u16) -> bool {
        let q = Self::level(word);
        q <= LIMIT && (q != LIMIT || word & 0x03f0 == 0) && (q != -LIMIT || word >> 10 == 0)
    }
    #[inline]
    fn level(word: u16) -> i32 {
        i32::from(word & 15) - 4
    }
    #[inline]
    fn apply(word: u16, benefit: Benefit, _ste: i64, shift: u32, stats: &mut Counters) -> u16 {
        let level = Self::level(word);
        let up = if level < LIMIT { benefit.up } else { 0 };
        let down = if level > -LIMIT { benefit.down } else { 0 };
        if up == 0 && down == 0 {
            return word;
        }
        let mut counter = |prev: u16, signal: i64, opposing: i64| {
            // Match the half-cell boundary (256 at shift+7) with
            // 64 counts at shift+5. Round symmetrically in both directions.
            let delta = pair_delta(signal, shift);
            stats.signals += u64::from(signal != 0);
            stats.rounded += u64::from(signal != 0 && delta == 0);
            let base = i64::from(prev);
            let kept = if DECAY {
                base - ((base + 8) >> 4)
            } else {
                base
            };
            if COMPETE && opposing > 0 {
                return 0;
            }
            (kept + delta * signal.signum()).max(0)
        };
        let a = counter((word >> 4) & 63, up, down);
        let b = counter(word >> 10, down, up);
        stats.opposed += u64::from(a > 0 && b > 0);
        // A single edge has a convex loss in the change of its activation.
        // Only one direction can have positive benefit in one observation.
        if a >= THRESHOLD || b >= THRESHOLD {
            debug_assert!((a >= THRESHOLD) ^ (b >= THRESHOLD));
            let dir = if a >= THRESHOLD { 1 } else { -1 };
            let next = level + dir;
            let cleared = Self::initial(next);
            if !KEEP || next == dir * LIMIT {
                return cleared;
            }
            // Retain at most half a threshold. Neither the old counter
            // nor the unused opposing credit belongs to the next level.
            let seed = ((a.max(b) - THRESHOLD) / 2).min(THRESHOLD / 2) as u16;
            stats.seeded += u64::from(seed != 0);
            stats.excess_kept += u64::from(seed);
            return cleared | (seed << if dir == 1 { 4 } else { 10 });
        }
        (word & 15) | ((a as u16) << 4) | ((b as u16) << 10)
    }
}

type Bin<const KEEP: bool> = Pair<false, false, 0, KEEP, true>;

struct Network<R> {
    words: Vec<u16>,
    rule: std::marker::PhantomData<R>,
}
impl<R: Rule> Network<R> {
    fn new(seed: u64) -> Self {
        let m = Model::new(INPUTS, HIDDEN, OUTPUTS, &mut Rng(seed));
        Self {
            words: m
                .trits
                .into_iter()
                .map(|t| R::initial(3 * i32::from(t)))
                .collect(),
            rule: std::marker::PhantomData,
        }
    }
    fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn read(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != COUNT * 2 {
            return Err("incorrect bank size".into());
        }
        let words = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect::<Vec<_>>();
        if !words.iter().copied().all(R::valid) {
            return Err("invalid level or pending transition".into());
        }
        Ok(Self {
            words,
            rule: std::marker::PhantomData,
        })
    }
    fn forward(&self, x: &Example) -> ([i32; HIDDEN], [i32; OUTPUTS]) {
        let (a, b) = self.words.split_at(SPLIT);
        let mut raw = [0; HIDDEN];
        for (h, row) in raw.iter_mut().zip(a.as_chunks::<INPUTS>().0) {
            *h = row
                .iter()
                .zip(&x.pixels)
                .map(|(&w, &p)| R::level(w) * i32::from(p))
                .sum();
        }
        let mut out = [0; OUTPUTS];
        for (v, row) in out.iter_mut().zip(b.as_chunks::<HIDDEN>().0) {
            *v = row
                .iter()
                .zip(&raw)
                .map(|(&w, &r)| R::level(w) * bank::activation(r))
                .sum();
        }
        (raw, out)
    }
    fn change(
        i: usize,
        w: &mut u16,
        g: Benefit,
        ste: i64,
        shift: u32,
        stats: &mut Counters,
    ) -> i32 {
        let q = R::level(*w);
        *w = R::apply(*w, g, ste, shift, stats);
        debug_assert!(R::valid(*w));
        let next = R::level(*w);
        stats.moved(i, q, next);
        next - q
    }

    fn step(&mut self, x: &Example, shift: [u32; 2], stats: &mut Counters) {
        let (raw, mut error) = self.forward(x);
        error[x.label] -= 1536;
        let (a, b) = self.words.split_at_mut(SPLIT);
        // Even with all pixels at 255, rows below this bound cannot
        // reach a nonzero activation within the chosen radius.
        let min_raw = if R::BIN {
            0
        } else if R::STE {
            768
        } else {
            768 - 255 * R::RADIUS.max(1)
        };
        for (j, row) in a.as_chunks_mut::<INPUTS>().0.iter_mut().enumerate() {
            let r = raw[j];
            if r < min_raw {
                continue;
            }
            let mut linear = 0i64;
            let mut square = 0i64;
            for (out, &e) in b.as_chunks::<HIDDEN>().0.iter().zip(&error) {
                let y = i64::from(R::level(out[j]));
                linear += 2 * i64::from(e) * y;
                square += y * y;
            }
            for (i, (w, &p)) in row.iter_mut().zip(&x.pixels).enumerate() {
                if p == 0 {
                    continue;
                }
                let edge = j * INPUTS + i;
                if R::BIN {
                    let gain = Benefit::bin(r, i32::from(p), linear, square);
                    Self::change(edge, w, gain, 0, shift[0], stats);
                } else if R::RADIUS == 0 {
                    let gain = Benefit::hidden(r, i32::from(p), linear, square);
                    Self::change(edge, w, gain, linear * i64::from(p) / 216, shift[0], stats);
                } else {
                    let probes =
                        crossings(r, i32::from(p), R::level(*w), R::RADIUS, linear, square);
                    let [up, down] = probes.map(|hit| hit.credit);
                    let diff = Self::change(edge, w, Benefit { up, down }, 0, shift[0], stats);
                    stats.probes.record(probes, shift[0], diff);
                }
            }
        }
        for (k, (row, &e)) in b
            .as_chunks_mut::<HIDDEN>()
            .0
            .iter_mut()
            .zip(&error)
            .enumerate()
        {
            for (j, (w, &r)) in row.iter_mut().zip(&raw).enumerate() {
                let h = bank::activation(r);
                if h != 0 {
                    Self::change(
                        SPLIT + k * HIDDEN + j,
                        w,
                        Benefit::output(h, e),
                        2 * i64::from(e) * i64::from(h) * 32 / 9,
                        shift[1],
                        stats,
                    );
                }
            }
        }
    }
    fn evaluate(&self, examples: &[Example]) -> Value {
        self.score(examples, |_| {})
    }

    fn score(&self, examples: &[Example], mut emit: impl FnMut(usize)) -> Value {
        let mut correct = 0;
        let mut loss = 0i64;
        for x in examples {
            let logits = self.forward(x).1.map(|v| v / 6);
            let mut best = 0;
            for (k, &v) in logits.iter().enumerate() {
                if v > logits[best] {
                    best = k;
                }
                let e = i64::from(v) - if k == x.label { 256 } else { 0 };
                loss += e * e;
            }
            emit(best);
            correct += usize::from(best == x.label);
        }
        let mut model = blake3::Hasher::new();
        for &w in &self.words {
            model.update(&[R::level(w) as u8]);
        }
        model.update(&[0]);
        model.update(&6i64.to_le_bytes());
        json!({"count":examples.len(),"correct":correct,"loss_sum":loss,
            "model":model.finalize().to_hex().to_string(),
            "bank":blake3::hash(&self.bytes()).to_hex().to_string()})
    }
}

fn trial<R: Rule>(dataset: &[Example], arm: &str, rates: Rates, seed: u64) -> Result<(), String> {
    let tune = seed == 101;
    let (train, rest) = dataset.split_at(55000);
    let eval = if tune { &rest[..1000] } else { &rest[1000..] };
    let mut net = Network::<R>::new(seed);
    let mut stats = Counters::new();
    let mut elapsed = Duration::ZERO;
    let mut curve = vec![];
    let blocks = if tune { 2 } else { 4 };
    for b in 0..=blocks {
        if b > 0 {
            let now = Instant::now();
            for t in (b - 1) * 5000..b * 5000 {
                net.step(
                    &train[training_index(seed, t, train.len())],
                    rates.shifts,
                    &mut stats,
                );
            }
            elapsed += now.elapsed();
        }
        let mut point = json!({
            "at": b*5000, "train_us": elapsed.as_micros(),
            "eval": net.evaluate(eval), "stats": stats.summary(),
            "numerator_reversals": stats.numerator.reversals, "probes": stats.probes.report()
        });
        if R::KEEP {
            point["seeded"] = json!(stats.seeded);
            point["excess_kept"] = json!(stats.excess_kept);
        }
        curve.push(point);
        if b * 2 == blocks {
            let bytes = net.bytes();
            drop(net);
            net = Network::read(&bytes)?;
            if bytes != net.bytes() {
                return Err("level restart mismatch".into());
            }
        }
    }
    println!(
        "{}",
        json!({"arm":arm,"seed":seed,"shift":rates.report(),"curve":curve,
      "bytes":size_of_val(net.words.as_slice()),"directions":stats.planes.iter().map(|p|p.last.len()).sum::<usize>(),
       "numerator_directions": stats.numerator.last.len(), "radius": R::RADIUS})
    );
    Ok(())
}

struct Rates {
    shifts: [u32; 2],
    split: bool,
}

impl Rates {
    fn parse(text: &str) -> Result<Self, String> {
        let pair = text.split_once(',');
        let (hidden, output) = pair.unwrap_or((text, text));
        let limit = if pair.is_some() { 11 } else { 7 };
        let parse = |v: &str| {
            v.parse::<u32>()
                .ok()
                .filter(|s| *s <= limit && s.to_string() == v)
                .ok_or_else(|| "invalid shift".to_owned())
        };
        Ok(Self {
            shifts: [parse(hidden)?, parse(output)?],
            split: pair.is_some(),
        })
    }
    fn report(&self) -> Value {
        if self.split {
            json!(self.shifts)
        } else {
            json!(self.shifts[0])
        }
    }
}

pub(super) fn run(root: &str, arm: &str, shift: &str, seed: &str) -> Result<(), String> {
    let seed = seed.parse::<u64>().map_err(|_| "bad seed")?;
    let shift = Rates::parse(shift)?;
    if !matches!(seed, 1..=5 | 101) {
        return Err("invalid trial".into());
    }
    let root = Path::new(root);
    let data = model::mnist(
        &root.join("train-images-idx3-ubyte"),
        &root.join("train-labels-idx1-ubyte"),
    )?;
    if data.len() != 60000 {
        return Err("expected training data".into());
    }
    match arm {
        "carry" => trial::<Carry<false>>(&data, arm, shift, seed),
        "ste" => trial::<Carry<true>>(&data, arm, shift, seed),
        "pair" => trial::<Pair<false, false>>(&data, arm, shift, seed),
        "probe1" => trial::<Pair<false, false, 1>>(&data, arm, shift, seed),
        "probe3" => trial::<Pair<false, false, 3>>(&data, arm, shift, seed),
        "probe8" => trial::<Pair<false, false, 8>>(&data, arm, shift, seed),
        "probe8_keep" => trial::<Pair<false, false, 8, true>>(&data, arm, shift, seed),
        "bin" => trial::<Bin<false>>(&data, arm, shift, seed),
        "bin_keep" => trial::<Bin<true>>(&data, arm, shift, seed),
        "decay" => trial::<Pair<true, false>>(&data, arm, shift, seed),
        "compete" => trial::<Pair<false, true>>(&data, arm, shift, seed),
        _ => Err("unknown nine-level rule".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    type Direct = Pair<false, false>;

    #[test]
    fn bin_average_equals_exhaustive_finite_losses() {
        for h in [0, 1, 3, 128, 1041] {
            for (error, weight) in [(-1536_i64, 4_i64), (257, -3), (0, 2), (503, 0)] {
                let loss = |s: i32| {
                    let diff = i64::from(s.max(0) / 768 - h);
                    (error + diff * weight).pow(2)
                };
                for x in 0..=255 {
                    let average = |sign| {
                        (0..768)
                            .map(|r| {
                                let s = 768 * h + r;
                                loss(s) - loss(s + sign * x)
                            })
                            .sum::<i64>()
                            / 768
                    };
                    let exact = Benefit {
                        up: average(1),
                        down: average(-1),
                    };
                    for r in [0, 1, 767] {
                        assert_eq!(
                            Benefit::bin(768 * h + r, x, 2 * error * weight, weight * weight),
                            exact
                        );
                    }
                }
            }
        }
        assert_eq!(Benefit::bin(-1, 255, 12345, 77), Benefit { up: 0, down: 0 });
    }

    #[test]
    fn excess_never_skips_levels_or_points_outward() {
        let mut stats = Counters::default();
        for bits in 0..=u16::MAX {
            if !Direct::valid(bits) {
                continue;
            }
            let q = Direct::level(bits);
            for (dir, offset) in [(1, 4), (-1, 10)] {
                let prev = (bits >> offset) & 63u16;
                for delta in [0u16, 1, 63, 64, 65, 66, 127, 255] {
                    let up = 9 * i64::from(delta);
                    let gain = if dir == 1 {
                        Benefit { up, down: 0 }
                    } else {
                        Benefit { up: 0, down: up }
                    };
                    let next = Bin::<true>::apply(bits, gain, i64::MAX, 0, &mut stats);
                    let ordinary = Direct::apply(bits, gain, 0, 0, &mut stats);
                    assert!(Direct::valid(next));
                    assert_eq!(Direct::level(next), Direct::level(ordinary));
                    if q == dir * LIMIT || delta + prev < 64 {
                        assert_eq!(ordinary, next);
                    } else {
                        assert_eq!(Direct::level(next), q + dir);
                        let kept = if q + dir == dir * LIMIT {
                            0
                        } else {
                            ((prev + delta - 64) / 2).min(32)
                        };
                        assert_eq!(next, ordinary | (kept << offset));
                        assert_eq!(
                            next,
                            Bin::<true>::apply(next, Benefit { up: 0, down: 0 }, 0, 0, &mut stats)
                        );
                    }
                }
            }
        }
        assert!(stats.seeded > 0 && stats.excess_kept <= 32 * stats.seeded);
    }

    #[test]
    fn bin_restart_discards_all_diagnostics() {
        let mut seed = Rng(147);
        let mut net = Network::<Bin<true>>::new(4);
        let mut stats = Counters::new();
        for _ in 0..6 {
            let x = Example {
                pixels: (0..INPUTS).map(|_| seed.below(256) as u8).collect(),
                label: seed.below(OUTPUTS as u64) as usize,
            };
            let mut copy = Network::<Bin<true>>::read(&net.bytes()).unwrap();
            copy.step(&x, [5, 6], &mut Counters::new());
            net.step(&x, [5, 6], &mut stats);
            assert_eq!(copy.bytes(), net.bytes());
        }
        assert!(stats.seeded > 0);
        assert_eq!(net.bytes().len(), 2 * COUNT);
    }

    #[test]
    fn roundtrip_all_words_and_levels() {
        for level in -4..=4 {
            let [a, b] = digits(level);
            assert!((-1..=1).contains(&a) && (-1..=1).contains(&b));
            assert_eq!(level, i32::from(3 * a + b));
            assert_eq!(Direct::level(Direct::initial(level)), level);
            assert_eq!(Carry::<true>::level(Carry::<true>::initial(level)), level);
        }
        for bits in 0..=u16::MAX {
            let q = Direct::level(bits);
            let valid = (-4..=4).contains(&q)
                && (q != 4 || (bits >> 4) % 64 == 0)
                && (q != -4 || bits < 1024);
            assert_eq!(Direct::valid(bits), valid);
            assert_eq!(Carry::<false>::valid(bits), bits != 32768);
            if valid {
                for g in [
                    Benefit { up: 0, down: 0 },
                    Benefit {
                        up: 1 << 20,
                        down: -1 << 21,
                    },
                    Benefit {
                        up: -1 << 21,
                        down: 1 << 20,
                    },
                ] {
                    let next = Direct::apply(bits, g, 0, 0, &mut Counters::default());
                    assert!(Direct::valid(next));
                    let change = Direct::level(next) - q;
                    assert!(change.abs() <= 1);
                    if change != 0 {
                        assert_eq!(next, Direct::initial(q + change));
                    }
                }
            }
        }
    }

    #[test]
    fn gains_equal_independent_integer_loss_changes() {
        let y = [-4, -1, 0, 1, 4, 2, -3, 0, 1, 2];
        let fixed = [27, -1503, 789, 285, 391, -187, 520, -295, 68, 34];
        for r in [-500, 0, 1, 512, 513, 767, 768, 769, 1022, 1434, 1536, 1800] {
            for p in [0, 1, 2, 17, 128, 254, 255] {
                let recompute = |amount: i32| {
                    let h = i64::from(amount.max(0) / 768);
                    fixed
                        .iter()
                        .zip(y)
                        .map(|(&x, w)| (x + h * w).pow(2))
                        .sum::<i64>()
                };
                let e: Vec<_> = fixed
                    .iter()
                    .zip(y)
                    .map(|(&x, w)| x + i64::from(bank::activation(r)) * w)
                    .collect();
                let linear = e.iter().zip(y).map(|(e, w)| 2 * e * w).sum();
                let square = y.iter().map(|w| w * w).sum();
                let gain = Benefit::hidden(r, p, linear, square);
                assert_eq!(gain.up, recompute(r) - recompute(r + p));
                assert_eq!(gain.down, recompute(r) - recompute(r - p));
                let v = Benefit::output(p, r);
                let err = i64::from(r);
                assert_eq!(v.up, err.pow(2) - (err + i64::from(p)).pow(2));
                assert_eq!(v.down, err.pow(2) - (err - i64::from(p)).pow(2));
            }
        }
    }

    #[test]
    fn directional_evidence_must_cross_and_is_cleared_on_transition() {
        let mut stats = Counters::default();
        let start = Direct::initial(1);
        let signal = Benefit { up: 9, down: -9 };
        let mut v = start;
        for i in 1..64 {
            v = Direct::apply(v, signal, 0, 0, &mut stats);
            assert_eq!(Direct::level(v), 1);
            assert_eq!(v >> 4, i);
        }
        assert_eq!(
            Direct::apply(v, signal, 0, 0, &mut stats),
            Direct::initial(2)
        );
        let old = start | (24 << 10);
        let noisy = Benefit { up: 9, down: 0 };
        assert_eq!(
            Pair::<false, true>::apply(old, noisy, 0, 0, &mut stats),
            start | (1 << 4)
        );
        assert_eq!(
            Pair::<true, false>::apply(old, noisy, 0, 0, &mut stats),
            start | (1 << 4) | (22 << 10)
        );
        assert_eq!(
            Direct::apply(Direct::initial(4), signal, 0, 0, &mut stats),
            Direct::initial(4)
        );
    }

    #[test]
    fn first_crossing_matches_exhaustive_legal_candidates() {
        // Compare the shortcut with a full loss recomputation, including
        // silence, endpoint directions, exact bin boundaries and integer ties.
        let weights = [-3_i64, 0, 2, 4];
        let bias = [137_i64, 42, 11, -45];
        for raw in [
            -1273, -1272, -1, 0, 2, 3, 511, 512, 513, 767, 768, 769, 1022, 1023, 1535, 1536, 2022,
            8192,
        ] {
            let activation = |v: i32| i64::from(v.max(0) / 768);
            let loss = |v| {
                weights
                    .iter()
                    .zip(bias)
                    .map(|(&w, b)| (w * activation(v) + b).pow(2))
                    .sum::<i64>()
            };
            let linear = weights
                .iter()
                .zip(bias)
                .map(|(&w, b)| 2 * w * (b + w * activation(raw)))
                .sum();
            let square = weights.iter().map(|w| w * w).sum();
            for x in 1..=255 {
                for q in -LIMIT..=LIMIT {
                    for radius in [1, 3, 8] {
                        let got = crossings(raw, x, q, radius, linear, square);
                        for (hit, dir) in got.into_iter().zip([1, -1]) {
                            let mut expected = Crossing::default();
                            for d in 1..=radius {
                                if !(-LIMIT..=LIMIT).contains(&(q + dir * d)) {
                                    break;
                                }
                                let next = raw + dir * d * x;
                                if activation(raw) != activation(next) {
                                    expected = Crossing {
                                        distance: d as usize,
                                        credit: (loss(raw) - loss(next)) / i64::from(d),
                                    };
                                    break;
                                }
                            }
                            assert_eq!(hit, expected, "{raw} {x} {q} {radius} {dir}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn one_level_probes_replay_the_direct_rule() {
        let mut a = Network::<Direct>::new(41);
        let mut b = Network::<Pair<false, false, 1>>::new(41);
        let mut sa = Counters::new();
        let mut sb = Counters::new();
        let mut rng = Rng(992);
        for i in 0..24 {
            let x = Example {
                pixels: (0..INPUTS).map(|_| rng.below(256) as u8).collect(),
                label: i % OUTPUTS,
            };
            let rates = [i as u32 % 12, 7];
            a.step(&x, rates, &mut sa);
            b.step(&x, rates, &mut sb);
            assert_eq!(a.words, b.words);
            assert_eq!(sa.summary(), sb.summary());
        }
        assert_eq!(sb.probes.triggered[0], sb.hidden_transitions);
        assert_eq!(sb.probes.reachable[1..], [0; 7]);
    }

    #[test]
    fn a_distant_score_can_only_trigger_one_legal_step() {
        let mut stats = Counters::new();
        let p = crossings(3, 255, 1, 3, -5400, 9);
        assert_eq!(
            p[0],
            Crossing {
                distance: 3,
                credit: 1797
            }
        );
        assert_eq!(p[1], Crossing::default());
        assert_eq!(crossings(3, 255, 2, 3, -5400, 9), [Crossing::default(); 2]);
        let word = Direct::apply(
            Direct::initial(1),
            Benefit {
                up: p[0].credit,
                down: p[1].credit,
            },
            0,
            0,
            &mut stats,
        );
        assert_eq!(word, Direct::initial(2));
        stats.probes.record(p, 0, Direct::level(word) - 1);
        assert_eq!(stats.probes.triggered[2], 1);
        // A balanced carry reverses the fine trit even on two forward steps.
        stats.moved(0, 0, 1);
        stats.moved(0, 1, 2);
        assert_eq!(stats.planes[1].reversals, 1);
        assert_eq!(stats.numerator.reversals, 0);
        stats.moved(0, 2, 1);
        assert_eq!(stats.numerator.reversals, 1);
    }

    #[test]
    fn rates_preserve_old_numbers_and_bound_both_layers() {
        for k in 0..=7 {
            let old = Rates::parse(&k.to_string()).unwrap();
            let pair = Rates::parse(&format!("{k},{k}")).unwrap();
            assert_eq!(old.report(), json!(k));
            assert_eq!(old.shifts, pair.shifts);
            assert_eq!(pair.report(), json!([k, k]));
        }
        assert_eq!(Rates::parse("0,11").unwrap().shifts, [0, 11]);
        for bad in ["", "8", "-1,1", "0,12", "12,0", "1,", ",1", "1,0,2", "1,01"] {
            assert!(Rates::parse(bad).is_err());
        }
    }

    #[test]
    fn two_rates_select_the_correct_layer_from_a_frozen_pass() {
        let mut rng = Rng(178);
        let x = Example {
            pixels: (0..INPUTS).map(|_| rng.below(256) as u8).collect(),
            label: 4,
        };
        let evolve = |s| {
            let mut bank = Network::<Direct>::new(3);
            let mut stats = Counters::new();
            bank.step(&x, s, &mut stats);
            (bank.words, stats)
        };
        let (fast, a) = evolve([0, 0]);
        let (slow, b) = evolve([11, 11]);
        let (mixed, c) = evolve([0, 11]);
        assert_ne!(fast[..SPLIT], slow[..SPLIT]);
        assert_ne!(fast[SPLIT..], slow[SPLIT..]);
        assert_eq!(mixed[..SPLIT], fast[..SPLIT]);
        assert_eq!(mixed[SPLIT..], slow[SPLIT..]);
        assert_eq!(c.hidden_transitions, a.hidden_transitions);
        assert_eq!(
            c.transitions - c.hidden_transitions,
            b.transitions - b.hidden_transitions
        );
    }

    fn resume<R: Rule>() {
        let mut rng = Rng(178);
        let mut bank = Network::<R>::new(3);
        let mut stats = Counters::new();
        for i in 0..5 {
            let x = Example {
                pixels: (0..INPUTS).map(|_| rng.below(256) as u8).collect(),
                label: i,
            };
            let mut restored = Network::<R>::read(&bank.bytes()).unwrap();
            bank.step(&x, [2, 4], &mut stats);
            restored.step(&x, [2, 4], &mut Counters::new());
            assert_eq!(bank.words, restored.words);
        }
        assert!(stats.transitions > 0);
        assert_eq!(
            stats.planes[0].changes + stats.planes[1].changes,
            stats.both + stats.transitions
        );
    }

    #[test]
    fn every_rule_resumes_without_direction_history() {
        resume::<Carry<false>>();
        resume::<Carry<true>>();
        resume::<Direct>();
        resume::<Pair<false, false, 1>>();
        resume::<Pair<false, false, 3>>();
        resume::<Pair<false, false, 8>>();
        resume::<Pair<true, false>>();
        resume::<Pair<false, true>>();
        assert!(Network::<Direct>::read(&[0; 15]).is_err());
        assert!(Network::<Direct>::read(&vec![255; 2 * COUNT]).is_err());
        assert!(Network::<Carry<false>>::read(&[0, 128].repeat(COUNT)).is_err());
    }
}
