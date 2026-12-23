//! Matched continuous and discrete controls for the small integer network.
use super::{Example, Model, Rng, Stats, training_index};
use serde_json::{Value, json};
use std::time::Instant;

const INPUTS: usize = 784;
const HIDDEN: usize = 128;
const CLASSES: usize = 10;
const SPLIT: usize = INPUTS * HIDDEN;
const WEIGHTS: usize = SPLIT + HIDDEN * CLASSES;

fn continuous_forward(w: &[f32], x: &Example) -> ([f32; HIDDEN], [f32; CLASSES]) {
    let mut h = [0.; HIDDEN];
    for (dst, row) in h.iter_mut().zip(w[..SPLIT].as_chunks::<INPUTS>().0) {
        let v: f32 = row
            .iter()
            .zip(&x.pixels)
            .map(|(&w, &a)| w * f32::from(a))
            .sum();
        *dst = (v / 256.).max(0.);
    }
    let mut out = [0.; CLASSES];
    for (dst, row) in out.iter_mut().zip(w[SPLIT..].as_chunks::<HIDDEN>().0) {
        *dst = row.iter().zip(&h).map(|(&w, &a)| w * a).sum::<f32>() / 8.;
    }
    (h, out)
}

fn continuous_step(w: &mut [f32], x: &Example, lr: f32) {
    let (h, mut err) = continuous_forward(w, x);
    err[x.label] -= 256.;
    let pixels: Vec<_> = x
        .pixels
        .iter()
        .enumerate()
        .filter(|(_, p)| **p != 0)
        .collect();
    let (first, second) = w.split_at_mut(SPLIT);
    for (j, row) in first.as_chunks_mut::<INPUTS>().0.iter_mut().enumerate() {
        if h[j] == 0. {
            continue;
        }
        let g = 2.
            * err
                .iter()
                .enumerate()
                .map(|(k, &e)| e * second[k * HIDDEN + j])
                .sum::<f32>()
            / 2048.;
        for &(i, &pixel) in &pixels {
            row[i] -= lr * g * f32::from(pixel);
        }
    }
    for (row, &e) in second.as_chunks_mut::<HIDDEN>().0.iter_mut().zip(&err) {
        for (weight, &v) in row.iter_mut().zip(&h) {
            *weight -= lr * e * v / 4.;
        }
    }
}

pub(super) fn teacher(m: &Model, train: &[Example], seed: u64, steps: u64) -> Vec<f32> {
    let mut w: Vec<_> = m.trits.iter().map(|&t| f32::from(t)).collect();
    for step in 0..steps {
        continuous_step(
            &mut w,
            &train[training_index(seed, step, train.len())],
            1. / 1024.,
        );
    }
    assert!(w.iter().all(|v| v.is_finite()));
    w
}

pub(super) fn targets(w: &[f32], x: &Example) -> Vec<i64> {
    let (_, out) = continuous_forward(w, x);
    out.iter()
        .enumerate()
        .map(|(i, &v)| {
            let hint = (v.clamp(-256., 512.) * 24.).round() as i64;
            (hint + if i == x.label { 3 * 256 * 24 } else { 0 }) / 4
        })
        .collect()
}

fn evaluate(w: &[f32], eval: &[Example]) -> Value {
    let mut correct = 0;
    let mut raw_loss = 0f64;
    let mut loss = 0i64;
    for x in eval {
        let (_, logits) = continuous_forward(w, x);
        let mut best = 0;
        for (k, &v) in logits.iter().enumerate() {
            assert!(v.is_finite());
            let target = if k == x.label { 256 } else { 0 };
            raw_loss += (f64::from(v) - target as f64).powi(2);
            loss += (v.trunc() as i64 - target).pow(2);
            if v.trunc() > logits[best].trunc() {
                best = k;
            }
        }
        correct += usize::from(best == x.label);
    }
    let mut hash = blake3::Hasher::new();
    for &v in w {
        hash.update(&v.to_le_bytes());
    }
    json!({"count":eval.len(),"correct":correct,"loss_sum":loss,"unrounded_loss":raw_loss,"model":hash.finalize().to_hex().to_string()})
}

// Shared shift from the layer maximum, with stochastic rounding from an
// independent RNG. No persistent momentum or high precision weight tensor.
fn shift_for(peak: u64, mu: u32) -> u32 {
    (64 - peak.leading_zeros()).saturating_sub(mu)
}

fn shift_update(w: &mut i8, g: i64, bits: u32, rng: &mut Rng, stats: &mut Stats, i: usize) {
    if g == 0 {
        return;
    }
    stats.nonzero += 1;
    let delta = if bits == 0 {
        g
    } else {
        (g + (rng.next() & ((1 << bits) - 1)) as i64) >> bits
    };
    stats.underflow += u64::from(delta == 0);
    let raw = i64::from(*w) - delta;
    let next = raw.clamp(-127, 127);
    stats.saturated += u64::from(raw != next);
    let dir = (next - i64::from(*w)).signum() as i8;
    if dir != 0 {
        stats.changes += 1;
        stats.reversals += u64::from(stats.last[i] == -dir);
        stats.last[i] = dir;
        *w = next as i8;
    }
}

fn integer_forward(w: &[i8], x: &Example) -> ([i64; HIDDEN], [i64; CLASSES]) {
    let mut h = [0; HIDDEN];
    for (v, row) in h.iter_mut().zip(w[..SPLIT].as_chunks::<INPUTS>().0) {
        let z = row
            .iter()
            .zip(&x.pixels)
            .map(|(&a, &p)| i64::from(a) * i64::from(p))
            .sum::<i64>();
        *v = (z / (256 * 32)).clamp(0, 127);
    }
    let mut out = [0; CLASSES];
    for (v, row) in out.iter_mut().zip(w[SPLIT..].as_chunks::<HIDDEN>().0) {
        *v = row
            .iter()
            .zip(&h)
            .map(|(&a, &v)| i64::from(a) * v)
            .sum::<i64>()
            / (8 * 32);
    }
    (h, out)
}

fn integer_step(w: &mut [i8], x: &Example, mu: u32, rng: &mut Rng, stats: &mut Stats) {
    let (h, mut err) = integer_forward(w, x);
    err[x.label] -= 256;
    let (first, second) = w.split_at_mut(SPLIT);
    let grad: [i64; HIDDEN] = std::array::from_fn(|j| {
        if h[j] == 0 {
            0
        } else {
            err.iter()
                .enumerate()
                .map(|(k, &e)| e * i64::from(second[k * HIDDEN + j]))
                .sum()
        }
    });
    let magnitude = |v: &[i64]| v.iter().copied().map(i64::unsigned_abs).max().unwrap();
    let x_peak = u64::from(*x.pixels.iter().max().unwrap());
    let a = shift_for(magnitude(&grad) * x_peak, mu);
    let b = shift_for(magnitude(&err) * magnitude(&h), mu);
    let pixels: Vec<_> = x
        .pixels
        .iter()
        .enumerate()
        .filter(|(_, p)| **p != 0)
        .collect();
    for (j, row) in first.as_chunks_mut::<INPUTS>().0.iter_mut().enumerate() {
        if grad[j] != 0 {
            for &(i, &v) in &pixels {
                shift_update(
                    &mut row[i],
                    grad[j] * i64::from(v),
                    a,
                    rng,
                    stats,
                    j * INPUTS + i,
                );
            }
        }
    }
    for (k, row) in second.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
        for (j, &v) in h.iter().enumerate() {
            shift_update(
                &mut row[j],
                err[k] * v,
                b,
                rng,
                stats,
                SPLIT + k * HIDDEN + j,
            );
        }
    }
}

fn evaluate_i8(w: &[i8], eval: &[Example]) -> Value {
    let mut correct = 0;
    let mut loss = 0i64;
    for x in eval {
        let (_, logits) = integer_forward(w, x);
        let mut best = 0;
        for (k, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = k;
            }
            loss += (v - if k == x.label { 256 } else { 0 }).pow(2);
        }
        correct += usize::from(best == x.label);
    }
    let digest = blake3::hash(&w.iter().map(|&x| x as u8).collect::<Vec<_>>());
    json!({"count":eval.len(),"correct":correct,"loss_sum":loss,"model":digest.to_hex().to_string()})
}

pub(super) fn run(
    m: Model,
    train: &[Example],
    eval: &[Example],
    arm: &str,
    param: u32,
    seed: u64,
    schedule: super::Schedule,
) -> Value {
    let steps = schedule.steps;
    let int = arm == "int8/shift";
    let (mut w, mut f): (Vec<i8>, Vec<f32>) = if int {
        (m.trits.into_iter().map(|a| a * 32).collect(), Vec::new())
    } else {
        (Vec::new(), m.trits.into_iter().map(f32::from).collect())
    };
    let mut rng = Rng(seed ^ 0x15badcafe);
    let mut stats = Stats::new(if int { WEIGHTS } else { 0 });
    let score = |w: &[i8], f: &[f32]| {
        if int {
            evaluate_i8(w, eval)
        } else {
            evaluate(f, eval)
        }
    };
    let mut curve = Vec::new();
    if schedule.at(0) {
        curve.push(json!({"at":0,"eval":score(&w,&f)}));
    }
    let mut start = Instant::now();
    let mut elapsed = std::time::Duration::ZERO;
    let lr = 2f32.powi(-5 - param as i32);
    for step in 0..steps {
        let x = &train[training_index(seed, step, train.len())];
        if int {
            integer_step(&mut w, x, param, &mut rng, &mut stats);
        } else {
            continuous_step(&mut f, x, lr);
        }
        if schedule.at(step + 1) {
            elapsed += start.elapsed();
            curve.push(json!({"at":step+1,"eval":score(&w,&f),"changes":stats.changes,"reversals":stats.reversals,"train_us":elapsed.as_micros()}));
            start = Instant::now();
        }
    }
    json!({"signal":if int {"int8-shift"} else {"continuous"},"curve":curve,"train_us":elapsed.as_micros(),
           "changes":stats.changes,"reversals":stats.reversals,"jumps":0,"saturated":stats.saturated,
           "underflow":stats.underflow,"nonzero":stats.nonzero,"state_bytes":0,
           "execution_bytes":if int {WEIGHTS} else {WEIGHTS*4},"instrumentation_bytes":stats.last.len()})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quantized_initialization_matches_original_when_hidden_fits() {
        let m = Model::new(INPUTS, HIDDEN, CLASSES, &mut Rng(911));
        let w = m.trits.iter().map(|&a| a * 32).collect::<Vec<_>>();
        let x = Example {
            pixels: (0..INPUTS).map(|i| (i % 131) as u8).collect(),
            label: 1,
        };
        let a = m.forward(&x);
        assert!(a.hidden.iter().all(|&x| x < 128));
        let (h, y) = integer_forward(&w, &x);
        assert_eq!(a.hidden, h);
        assert_eq!(a.output, y);
    }
    #[test]
    fn integer_update_uses_symmetric_caps_and_independent_rounding() {
        assert_eq!(shift_for(0, 2), 0);
        assert_eq!(shift_for(256, 3), 6);
        let mut rng = Rng(271);
        let mut stats = Stats::new(1);
        let mut w = 127;
        shift_update(&mut w, -512, 2, &mut rng, &mut stats, 0);
        assert_eq!(w, 127);
        shift_update(&mut w, 1024, 2, &mut rng, &mut stats, 0);
        assert_eq!(w, -127);
        assert_eq!(stats.saturated, 2);
        let mut total = 0;
        for _ in 0..2048 {
            w = 0;
            shift_update(&mut w, -1, 1, &mut rng, &mut stats, 0);
            total += i32::from(w);
        }
        assert!((930..1120).contains(&total));
    }
}
