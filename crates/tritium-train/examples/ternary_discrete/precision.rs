//! Validation-only precision sweep for the fixed finite P2 bank.
//! Each edge stores just its two evidence codes. No floating-point path.
use super::bank::{self, COUNT, HIDDEN, INPUTS, OUTPUTS, SPLIT};
use super::{Example, Model, Rng, Stats, model, training_index};
use serde_json::{Value, json};
use std::{
    path::Path,
    time::{Duration, Instant},
};

fn digit(a: i32) -> i8 {
    i8::from(a >= 256) - i8::from(a <= -256)
}

trait Field {
    const BITS: u32;
    const MASK: u32 = (1 << Self::BITS) - 1;
    const SIGN: u32 = 1 << (Self::BITS - 1);
    fn magnitude(code: i32) -> i32;
    fn quantize(value: i32) -> i32;
    #[inline]
    fn store(value: i32, _counter: u64) -> u32 {
        Self::encode(value)
    }

    #[inline]
    fn decode(bits: u32) -> i32 {
        let v = (bits & Self::MASK) as i32;
        let code = if v >= Self::SIGN as i32 {
            v - (1 << Self::BITS)
        } else {
            v
        };
        Self::magnitude(code.abs()) * code.signum()
    }

    #[inline]
    fn encode(value: i32) -> u32 {
        let a = value.abs();
        let mut code = Self::quantize(a).min(Self::SIGN as i32 - 1);
        // Quantization cannot be the event that crosses a trit boundary.
        if a < 256 && Self::magnitude(code) >= 256 {
            code -= 1;
        }
        (value.signum() * code) as u32 & Self::MASK
    }
}

struct Linear<const BITS: u32, const SHIFT: u32>;
impl<const BITS: u32, const SHIFT: u32> Field for Linear<BITS, SHIFT> {
    const BITS: u32 = BITS;
    #[inline]
    fn magnitude(code: i32) -> i32 {
        code << SHIFT
    }
    #[inline]
    fn quantize(value: i32) -> i32 {
        (value + ((1 << SHIFT) >> 1)) >> SHIFT
    }
}

struct Tapered;
impl Field for Tapered {
    const BITS: u32 = 8;
    #[inline]
    fn magnitude(code: i32) -> i32 {
        let region = code >> 4;
        if region <= 1 {
            code * 16
        } else {
            (16 + (code & 15)) << (region + 3)
        }
    }
    #[inline]
    fn quantize(value: i32) -> i32 {
        if value < 512 {
            return (value + 8) >> 4;
        }
        let shift = value.ilog2() - 4;
        let rounded = (value + (1 << (shift - 1))) >> shift;
        ((shift - 4) as i32) * 16 + rounded
    }
}

type Exact = Linear<16, 0>;

// Counter-based SplitMix64 finalizer. The step, edge and plane select the
// draw independently of sparsity, traversal order or checkpoint boundaries.
#[inline]
fn draw(counter: u64) -> u32 {
    let mut x = counter.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 32) as u32
}

#[inline]
fn sample_key(seed: u64, step: u64) -> u64 {
    const { assert!(COUNT <= 1 << 17) };
    debug_assert!(seed < 1 << 16 && step < 1 << 30);
    (seed << 48) | (step << 18)
}

struct Stochastic<F>(std::marker::PhantomData<F>);

impl<F: Field> Stochastic<F> {
    #[inline]
    fn round(value: i32, random: u32) -> u32 {
        // Adjacent codes are separated by powers of two. Clip the two
        // endpoints of the neutral region and the two storage extremes.
        let a = value.abs();
        let limit = F::SIGN as i32 - 1;
        let near = F::quantize(a).min(limit);
        let lo = near - i32::from(F::magnitude(near) > a);
        let base = F::magnitude(lo);
        let code = if a == base || lo == limit || (a < 256 && F::magnitude(lo + 1) >= 256) {
            lo
        } else {
            let span = (F::magnitude(lo + 1) - base) as u32;
            debug_assert!(span.is_power_of_two());
            lo + i32::from((random & (span - 1)) < (a - base) as u32)
        };
        (value.signum() * code) as u32 & F::MASK
    }
}

impl<F: Field> Field for Stochastic<F> {
    const BITS: u32 = F::BITS;
    #[inline]
    fn magnitude(code: i32) -> i32 {
        F::magnitude(code)
    }
    #[inline]
    fn quantize(a: i32) -> i32 {
        F::quantize(a)
    }
    #[inline]
    fn store(value: i32, counter: u64) -> u32 {
        Self::round(value, draw(counter))
    }
}

#[derive(Debug)]
struct Diagnostics {
    moves: Stats,
    clamped: u64,
    attempted: u64,
    rounded_away: u64,
    approximated: u64,
}

impl Diagnostics {
    fn new() -> Self {
        Self {
            moves: Stats::new(COUNT),
            clamped: 0,
            attempted: 0,
            rounded_away: 0,
            approximated: 0,
        }
    }
    fn record<F: Field>(&mut self, i: usize, old: i32, new: i32, code: u32) {
        if old == new {
            return;
        }
        let saved = F::decode(code);
        self.clamped += u64::from(new.abs() > F::magnitude(F::SIGN as i32 - 1));
        self.attempted += 1;
        self.rounded_away += u64::from(saved == old);
        self.approximated += u64::from(saved != new);
        let mut before = digit(old);
        self.moves.change(i, &mut before, digit(saved));
    }
    fn row(&self) -> Value {
        json!({"changes":self.moves.changes,"reversals":self.moves.reversals,
        "jumps":self.moves.jumps,"storage_clamps":self.clamped,
        "attempted":self.attempted,"rounded_away":self.rounded_away,"approximated":self.approximated})
    }
}

struct Packed<A, B, const N: usize> {
    edges: Vec<[u8; N]>,
    fields: std::marker::PhantomData<(A, B)>,
}

impl<A: Field, B: Field, const N: usize> Packed<A, B, N> {
    fn encode_codes(a: u32, b: u32) -> [u8; N] {
        let bytes = (a | (b << A::BITS)).to_le_bytes();
        std::array::from_fn(|i| bytes[i])
    }
    fn fields(edge: [u8; N]) -> (u32, u32) {
        let mut raw = [0u8; 4];
        raw[..N].copy_from_slice(&edge);
        let bits = u32::from_le_bytes(raw);
        (bits & A::MASK, bits >> A::BITS)
    }
    fn recover(edge: [u8; N]) -> u32 {
        let (a, b) = Self::fields(edge);
        (A::decode(a) as u16 as u32) | ((B::decode(b) as u16 as u32) << 16)
    }
    fn number(edge: [u8; N]) -> i32 {
        bank::weight(Self::recover(edge))
    }
    fn from_trits(trits: &[i8]) -> Self {
        assert_eq!(8 * N, (A::BITS + B::BITS) as usize);
        assert_eq!(trits.len(), COUNT);
        let edges = trits
            .iter()
            .map(|&v| Self::encode_codes(A::encode(i32::from(v) * 512), 0))
            .collect();
        Self {
            edges,
            fields: std::marker::PhantomData,
        }
    }
    fn restore(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != N * COUNT || N * 8 != (A::BITS + B::BITS) as usize {
            return Err("incorrect P2 bank length".into());
        }
        let edges = bytes.as_chunks::<N>().0;
        if edges.iter().any(|&edge| {
            let (a, b) = Self::fields(edge);
            a == A::SIGN || b == B::SIGN
        }) {
            return Err("reserved minimum evidence code".into());
        }
        Ok(Self {
            edges: edges.to_vec(),
            fields: std::marker::PhantomData,
        })
    }
    #[inline]
    fn update(
        edge: &mut [u8; N],
        i: usize,
        from: u32,
        to: u32,
        stats: &mut [Diagnostics; 2],
        key: u64,
    ) {
        if from == to {
            return;
        }
        let lo = to as i16 as i32;
        let hi = (to as i32) >> 16;
        let counter = key | ((i as u64) << 1);
        let a = A::store(lo, counter);
        let b = B::store(hi, counter | 1);
        stats[0].record::<A>(i, from as i16 as i32, lo, a);
        stats[1].record::<B>(i, (from as i32) >> 16, hi, b);
        *edge = Self::encode_codes(a, b);
    }

    fn forward(&self, x: &Example) -> ([i32; HIDDEN], [i32; OUTPUTS]) {
        let (a, b) = self.edges.split_at(SPLIT);
        let mut raw = [0; HIDDEN];
        for (value, row) in raw.iter_mut().zip(a.as_chunks::<INPUTS>().0) {
            *value = row
                .iter()
                .zip(&x.pixels)
                .map(|(&e, &v)| Self::number(e) * i32::from(v))
                .sum();
        }
        let mut logits = [0; OUTPUTS];
        for (value, row) in logits.iter_mut().zip(b.as_chunks::<HIDDEN>().0) {
            *value = row
                .iter()
                .zip(raw)
                .map(|(&e, v)| Self::number(e) * bank::activation(v))
                .sum();
        }
        (raw, logits)
    }

    fn step(&mut self, x: &Example, stats: &mut [Diagnostics; 2], key: u64) {
        let (raw, mut err) = self.forward(x);
        err[x.label] -= 1536;
        let (first, second) = self.edges.split_at_mut(SPLIT);
        for (j, row) in first.as_chunks_mut::<INPUTS>().0.iter_mut().enumerate() {
            if raw[j] < 3 {
                continue;
            }
            let mut linear = 0;
            let mut square = 0;
            for (k, w) in second.as_chunks::<HIDDEN>().0.iter().enumerate() {
                let y = Self::number(w[j]);
                linear += 2 * err[k] * y;
                square += y * y;
            }
            for (i, (e, &pixel)) in row.iter_mut().zip(&x.pixels).enumerate() {
                if pixel != 0 {
                    let from = Self::recover(*e);
                    Self::update(
                        e,
                        j * INPUTS + i,
                        from,
                        bank::hidden(from, pixel, raw[j], linear, square),
                        stats,
                        key,
                    );
                }
            }
        }
        for (k, row) in second.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
            for (j, e) in row.iter_mut().enumerate() {
                let from = Self::recover(*e);
                Self::update(
                    e,
                    SPLIT + k * HIDDEN + j,
                    from,
                    bank::output(from, raw[j], err[k]),
                    stats,
                    key,
                );
            }
        }
    }

    fn evaluate(&self, valid: &[Example]) -> Value {
        let mut hit = 0usize;
        let mut loss = 0i64;
        for x in valid {
            let logits = self.forward(x).1.map(|v| v / 6);
            let mut best = 0;
            for (k, &v) in logits.iter().enumerate() {
                if v > logits[best] {
                    best = k;
                }
                let d = i64::from(v) - if k == x.label { 256 } else { 0 };
                loss += d * d;
            }
            hit += usize::from(best == x.label);
        }
        let mut hash = blake3::Hasher::new();
        for &edge in &self.edges {
            hash.update(&[Self::number(edge) as u8]);
        }
        hash.update(&[0]);
        hash.update(&6i64.to_le_bytes());
        json!({"count":valid.len(),"correct":hit,"loss_sum":loss,"model":hash.finalize().to_hex().to_string(),
            "bank":blake3::hash(self.edges.as_flattened()).to_hex().to_string()})
    }
}

fn trial<A: Field, B: Field, const N: usize>(
    dataset: &[Example],
    arm: &str,
    seed: u64,
) -> Result<(), String> {
    let (train, rest) = dataset.split_at(55_000);
    let valid = &rest[1000..];
    let mut net =
        Packed::<A, B, N>::from_trits(&Model::new(INPUTS, HIDDEN, OUTPUTS, &mut Rng(seed)).trits);
    let mut diagnostics = std::array::from_fn(|_| Diagnostics::new());
    let mut elapsed = Duration::ZERO;
    let mut curve = vec![];
    for block in 0..=4 {
        let at = block * 5000;
        if block != 0 {
            let start = Instant::now();
            for step in (at - 5000)..at {
                net.step(
                    &train[training_index(seed, step, train.len())],
                    &mut diagnostics,
                    sample_key(seed, step),
                );
            }
            elapsed += start.elapsed();
        }
        let eval = net.evaluate(valid);
        if block == 2 {
            // Reconstruct only from the bytes the codec stores.
            let bytes = net.edges.as_flattened().to_vec();
            drop(net);
            net = Packed::restore(&bytes)?;
            if bytes != net.edges.as_flattened() {
                return Err("P2 resume mismatch".into());
            }
        }
        curve.push(json!({"at":at,"eval":eval,"train_us":elapsed.as_micros(),
            "coarse":diagnostics[0].row(),"fine":diagnostics[1].row()}));
    }
    println!(
        "{}",
        json!({"arm":arm,"seed":seed,"curve":curve,
        "state_bytes":size_of_val(net.edges.as_slice()),
        "direction_bytes":diagnostics.iter().map(|x|x.moves.last.len()).sum::<usize>(),
        "bits":[A::BITS,B::BITS]})
    );
    Ok(())
}

pub(super) fn run(root: &str, arm: &str, seed: &str) -> Result<(), String> {
    let seed = seed.parse::<u64>().map_err(|_| "invalid seed")?;
    if !(1..=5).contains(&seed) {
        return Err("unexpected validation seed".into());
    }
    let dir = Path::new(root);
    let data = model::mnist(
        &dir.join("train-images-idx3-ubyte"),
        &dir.join("train-labels-idx1-ubyte"),
    )?;
    if data.len() != 60_000 {
        return Err("expected 60000 training images".into());
    }
    match arm {
        "exact" => trial::<Exact, Exact, 4>(&data, arm, seed),
        "coarse" => trial::<Exact, Tapered, 3>(&data, arm, seed),
        "fine" => trial::<Tapered, Exact, 3>(&data, arm, seed),
        "linear12" => trial::<Linear<12, 2>, Linear<12, 2>, 3>(&data, arm, seed),
        "wide12" => trial::<Linear<12, 4>, Linear<12, 4>, 3>(&data, arm, seed),
        "linear8" => trial::<Linear<8, 4>, Linear<8, 4>, 2>(&data, arm, seed),
        "wide8" => trial::<Linear<8, 6>, Linear<8, 6>, 2>(&data, arm, seed),
        "tapered8" => trial::<Tapered, Tapered, 2>(&data, arm, seed),
        "sr-fine" => trial::<Stochastic<Tapered>, Exact, 3>(&data, arm, seed),
        "sr-coarse" => trial::<Exact, Stochastic<Tapered>, 3>(&data, arm, seed),
        "sr-tapered8" => trial::<Stochastic<Tapered>, Stochastic<Tapered>, 2>(&data, arm, seed),
        "sr-linear8" => {
            trial::<Stochastic<Linear<8, 4>>, Stochastic<Linear<8, 4>>, 2>(&data, arm, seed)
        }
        "sr-wide8" => {
            trial::<Stochastic<Linear<8, 6>>, Stochastic<Linear<8, 6>>, 2>(&data, arm, seed)
        }
        "sr-linear12" => {
            trial::<Stochastic<Linear<12, 2>>, Stochastic<Linear<12, 2>>, 3>(&data, arm, seed)
        }
        _ => Err("unknown P2 precision".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{planes::Planes, signal::Scale};

    fn stochastic_field<F: Field>() {
        type S<F> = Stochastic<F>;
        for code in 0..F::SIGN as i32 - 1 {
            let base = F::magnitude(code);
            let next = F::magnitude(code + 1);
            let span = next - base;
            assert!(span > 0 && (span as u32).is_power_of_two());
            for v in base..next {
                // The random integer is uniform on the low log2(span) bits.
                // The expected value is exact apart from the neutral boundary.
                let mut sum = 0i64;
                for r in 0..span as u32 {
                    let encoded = S::<F>::round(v, r);
                    let x = F::decode(encoded);
                    assert_ne!(encoded, F::SIGN);
                    assert!(x == base || x == next);
                    assert_eq!(digit(x), digit(v));
                    assert_eq!(F::decode(S::<F>::round(-v, r)), -x);
                    sum += i64::from(x);
                }
                let mean = if v < 256 && next == 256 { base } else { v };
                assert_eq!(sum, i64::from(mean) * i64::from(span));
            }
        }
        let last = F::magnitude(F::SIGN as i32 - 1);
        for value in last..=32767 {
            for r in [0, u32::MAX] {
                assert_eq!(F::decode(S::<F>::round(value, r)), last);
                assert_eq!(F::decode(S::<F>::round(-value, r)), -last);
            }
        }
    }

    #[test]
    fn stochastic_rounding_keeps_the_region_and_interpolates_each_gap() {
        stochastic_field::<Linear<8, 6>>();
        stochastic_field::<Linear<8, 4>>();
        stochastic_field::<Linear<12, 2>>();
        stochastic_field::<Tapered>();
        assert_eq!(draw(0), 0xe220_a839);
        assert_eq!(draw(1), 0x910a_2dec);
        assert_ne!(sample_key(1, 2), sample_key(2, 1));
    }

    #[test]
    fn stochastic_replay_needs_no_per_edge_random_state() {
        type TestBank = Packed<Stochastic<Tapered>, Stochastic<Linear<8, 4>>, 2>;
        let mut rng = Rng(714);
        let model = Model::new(INPUTS, HIDDEN, OUTPUTS, &mut rng);
        let mut full = TestBank::from_trits(&model.trits);
        let mut resumed = TestBank::from_trits(&model.trits);
        let mut stats = std::array::from_fn(|_| Diagnostics::new());
        let mut fresh = std::array::from_fn(|_| Diagnostics::new());
        for step in 0..8 {
            let sample = Example {
                label: step as usize % OUTPUTS,
                pixels: (0..INPUTS).map(|_| rng.below(256) as u8).collect(),
            };
            let key = sample_key(3, step);
            if step == 4 {
                resumed = TestBank::restore(resumed.edges.as_flattened()).unwrap();
                fresh = std::array::from_fn(|_| Diagnostics::new());
            }
            full.step(&sample, &mut stats, key);
            resumed.step(&sample, &mut fresh, key);
            assert_eq!(full.edges, resumed.edges);
        }
        assert_ne!(full.edges, TestBank::from_trits(&model.trits).edges);
        // Skipped updates must never advance another edge's random draw.
        let key = sample_key(5, 19_999);
        let mut forward = TestBank::from_trits(&model.trits);
        let mut reverse = TestBank::from_trits(&model.trits);
        let update = |net: &mut TestBank, i: usize, diag: &mut [Diagnostics; 2]| {
            let edge = &mut net.edges[i];
            let from = TestBank::recover(*edge);
            TestBank::update(edge, i, from, 37 | (39 << 16), diag, key);
        };
        for i in 0..COUNT {
            update(&mut forward, i, &mut stats);
        }
        for i in (0..COUNT).rev() {
            update(&mut reverse, i, &mut fresh);
        }
        assert_eq!(forward.edges, reverse.edges);
        assert!(forward.edges.windows(2).any(|w| w[0] != w[1]));
    }

    fn check_field<F: Field>() {
        let mut previous = i32::MIN;
        for value in -32_767..=32_767 {
            let code = F::encode(value);
            let actual = F::decode(code);
            assert_ne!(code, F::SIGN);
            assert!(actual >= previous);
            assert_eq!(digit(actual), digit(value));
            assert_eq!(F::decode(F::encode(-value)), -actual);
            assert_eq!(F::encode(actual), code);
            previous = actual;
        }
        for code in 0..=F::MASK {
            if code != F::SIGN {
                assert_eq!(F::encode(F::decode(code)), code);
            }
        }
    }
    #[test]
    fn all_counters_keep_their_digit_when_stored() {
        check_field::<Exact>();
        check_field::<Linear<12, 2>>();
        check_field::<Linear<12, 4>>();
        check_field::<Linear<8, 4>>();
        check_field::<Linear<8, 6>>();
        check_field::<Tapered>();
        assert_eq!(Tapered::decode(32), 512);
        assert_eq!(Tapered::decode(127), 31744);
        assert_eq!(Tapered::encode(255), 15);
        assert_eq!(Tapered::encode(256), 16);
        assert_eq!(Tapered::encode(32767), 127);
    }

    fn layout<A: Field, B: Field, const N: usize>() {
        let mut bytes = vec![0u8; N * COUNT];
        for (i, e) in bytes.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            let a = A::encode((i % 65535) as i32 - 32767);
            let b = B::encode(((i * 6037) % 65535) as i32 - 32767);
            *e = Packed::<A, B, N>::encode_codes(a, b);
            assert_eq!(Packed::<A, B, N>::fields(*e), (a, b));
        }
        let state = Packed::<A, B, N>::restore(&bytes).unwrap();
        assert_eq!(bytes, state.edges.as_flattened());
        assert!(Packed::<A, B, N>::restore(&bytes[..bytes.len() - 1]).is_err());
        for (a, b) in [(0, B::SIGN), (A::SIGN, 0)] {
            bytes[..N].copy_from_slice(&Packed::<A, B, N>::encode_codes(a, b));
            assert!(Packed::<A, B, N>::restore(&bytes).is_err());
        }
    }

    #[test]
    fn physical_lengths_resume_and_invalid_codes() {
        layout::<Exact, Exact, 4>();
        layout::<Exact, Tapered, 3>();
        layout::<Tapered, Exact, 3>();
        layout::<Linear<12, 4>, Linear<12, 4>, 3>();
        layout::<Tapered, Tapered, 2>();
    }

    #[test]
    fn exact_updates_match_the_explicit_p2_network() {
        let mut rng = Rng(432);
        let model = Model::new(INPUTS, HIDDEN, OUTPUTS, &mut rng);
        let mut packed = Packed::<Exact, Exact, 4>::from_trits(&model.trits);
        let mut control = Planes::new(model, "salt/cost", 3, 20000);
        control.set_scale(Scale::Fixed(6));
        let mut diagnostics = std::array::from_fn(|_| Diagnostics::new());
        let mut eval = vec![];
        for step in 0..12 {
            let x = Example {
                label: step as usize % OUTPUTS,
                pixels: (0..INPUTS).map(|_| rng.below(256) as u8).collect(),
            };
            control.step(&x, step);
            packed.step(&x, &mut diagnostics, sample_key(1, step));
            let expected = control.pairs().unwrap();
            assert!(
                packed
                    .edges
                    .iter()
                    .zip(expected)
                    .all(|(&a, b)| u32::from_le_bytes(a) == b)
            );
            eval.push(x);
        }
        let a = packed.evaluate(&eval);
        let b = control.evaluate(&eval);
        for key in ["correct", "count", "loss_sum", "model"] {
            assert_eq!(a[key], b[key]);
        }
        let reference = control.stats();
        for key in ["changes", "reversals", "jumps"] {
            let n: u64 = diagnostics
                .iter()
                .map(|d| d.row()[key].as_u64().unwrap())
                .sum();
            assert_eq!(reference[key], n);
        }
    }
}
