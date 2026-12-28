//! CPU byte language model pilot. Supply separate train and evaluation files.
//! A causal additive logit table per lag. Modes share initialization and batches.
use serde_json::json;
use tritium_train::{Eat, Optimizer};

const V: usize = 256;
const LAGS: usize = 4;
const N: usize = LAGS * V * V;
const BATCH: usize = 128;
const LR: f32 = 0.6;
const SCALE: f32 = 0.75;

fn rows(prefix: &[u8]) -> [usize; LAGS] {
    std::array::from_fn(|i| (i * V + usize::from(prefix[LAGS - 1 - i])) * V)
}

fn probabilities(w: &[f32], indices: &[usize; LAGS]) -> [f32; V] {
    let mut p = [0.; V];
    for &row in indices {
        for (v, a) in p.iter_mut().zip(&w[row..row + V]) {
            *v += a;
        }
    }
    // All arms are bounded, including the continuous control.
    let mut sum = 0.;
    for v in &mut p {
        *v = (*v * SCALE).exp();
        sum += *v;
    }
    for v in &mut p {
        *v /= sum;
    }
    p
}

fn bpb(w: &[f32], data: &[u8]) -> f64 {
    data.windows(LAGS + 1)
        .map(|x| -f64::from(probabilities(w, &rows(x))[usize::from(x[LAGS])]).log2())
        .sum::<f64>()
        / (data.len() - LAGS) as f64
}

// Exact cross-entropy change for moving one active logit by delta.
// At zero average both legal slopes. At either boundary only move inward.
fn credit(p: f32, target: bool, trit: f32) -> f32 {
    let up = (p * SCALE.exp_m1()).ln_1p();
    let down = -(p * (-SCALE).exp_m1()).ln_1p();
    let slope = if trit < 0. {
        up
    } else if trit > 0. {
        down
    } else {
        (up + down) * 0.5
    };
    slope - if target { SCALE } else { 0. }
}

fn run(mode: &str, seed: u64, train: &[u8], test: &[u8], steps: usize) {
    let mut rng = seed;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut w: Vec<_> = (0..N)
        .map(|_| match next() % 32 {
            0 => -1.,
            1 => 1.,
            _ => 0.,
        })
        .collect();
    let eat = Eat::new(LR);
    let mut state = if matches!(mode, "eat" | "finite") {
        eat.init_state(N)
    } else {
        vec![]
    };
    let mut master = if mode == "ste" { w.clone() } else { vec![] };
    let mut g = vec![0.; N];
    let mut last = vec![0_i8; N];
    let (mut moves, mut reversals) = (0_u64, 0_u64);
    let mut old = vec![0.; N];
    let initial = bpb(&w, test);
    let start = std::time::Instant::now();
    for step in 1..=steps {
        old.copy_from_slice(&w);
        g.fill(0.);
        for _ in 0..BATCH {
            let i = next() as usize % (train.len() - LAGS);
            let indices = rows(&train[i..]);
            let mut p = probabilities(&w, &indices);
            let label = train[i + LAGS] as usize;
            if mode == "finite" {
                for r in indices {
                    for (j, prob) in p.iter().enumerate() {
                        g[r + j] += credit(*prob, j == label, w[r + j]) / BATCH as f32;
                    }
                }
                continue;
            }
            p[label] -= 1.;
            for r in indices {
                for (grad, v) in g[r..r + V].iter_mut().zip(p) {
                    *grad += v * (SCALE / BATCH as f32);
                }
            }
        }
        match mode {
            "eat" | "finite" => eat.step(step as u64, &mut w, &g, &mut state),
            "ste" => {
                for ((m, v), grad) in master.iter_mut().zip(&mut w).zip(&g) {
                    *m -= LR * grad;
                    *v = m.round().clamp(-1., 1.);
                }
            }
            "sgd" => {
                for (v, grad) in w.iter_mut().zip(&g) {
                    *v = (*v - LR * grad).clamp(-1., 1.);
                }
            }
            _ => unreachable!(),
        }
        if mode != "sgd" {
            for ((v, prev), dir) in w.iter().zip(&old).zip(&mut last) {
                if v != prev {
                    let d = if v > prev { 1 } else { -1 };
                    moves += 1;
                    reversals += u64::from(*dir == -d);
                    *dir = d;
                }
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"mode":mode,"seed":seed,"parameters":N,"lags":LAGS,"lr":LR,
        "batch":BATCH,"steps":steps,"scale":SCALE,"train_bytes":train.len(),"evaluation_bytes":test.len(),
        "train_b3":blake3::hash(train).to_hex().to_string(),"evaluation_b3":blake3::hash(test).to_hex().to_string(),
        "model_bytes":w.len()*4,"state_bytes":(state.len()+master.len())*4,"gradient_bytes":g.len()*4,
        "initial_bits_per_byte":initial,"bits_per_byte":bpb(&w,test),"training_seconds":elapsed,
        "moves":(mode!="sgd").then_some(moves),"reversals":(mode!="sgd").then_some(reversals)})
    );
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("expected TRAIN EVAL STEPS SEEDS".into());
    }
    let train = std::fs::read(&args[1])?;
    let test = std::fs::read(&args[2])?;
    let steps: usize = args[3].parse()?;
    let seeds: u64 = args[4].parse()?;
    if train.len() <= LAGS || test.len() <= LAGS || train == test || steps == 0 || seeds == 0 {
        return Err("expected distinct corpora and positive steps and seeds".into());
    }
    for seed in 1..=seeds {
        for mode in ["eat", "ste", "sgd", "finite"] {
            run(mode, seed, &train, &test, steps);
        }
    }
    Ok(())
}

#[test]
fn causal_and_uniform() {
    assert_eq!(rows(b"abcdX"), rows(b"abcdY"));
    assert_eq!(bpb(&vec![0.; N], b"abcdef"), 8.);
}

#[test]
fn exact_legal_slopes() {
    let idx = rows(b"data");
    let mut w = vec![0.; N];
    for label in [1, 2] {
        let mut loss = [0.; 3];
        let mut actual = [0.; 3];
        for (i, v) in [-1., 0., 1.].into_iter().enumerate() {
            w[idx[0] + 1] = v;
            let p = probabilities(&w, &idx);
            loss[i] = -p[label].ln();
            actual[i] = credit(p[1], label == 1, v);
        }
        let want = [
            loss[1] - loss[0],
            (loss[2] - loss[0]) * 0.5,
            loss[2] - loss[1],
        ];
        for (a, b) in actual.into_iter().zip(want) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
