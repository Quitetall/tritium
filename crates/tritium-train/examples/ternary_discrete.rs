//! Controlled experiments on full-coverage finite integer loss credit.
//! See scripts/run-eat-discrete.py for the fixed split, sweep and paired comparison.
#[path = "ternary_discrete/bank.rs"]
mod bank;
#[path = "ternary_discrete/controls.rs"]
mod controls;
#[path = "ternary_discrete/credit.rs"]
mod credit;
#[path = "ternary_discrete/levels.rs"]
mod levels;
#[allow(dead_code)]
#[path = "ternary_lab/model.rs"]
mod model;
#[allow(dead_code)]
#[path = "ternary_lab/numeric.rs"]
mod numeric;
#[path = "ternary_discrete/planes.rs"]
mod planes;
#[path = "ternary_discrete/precision.rs"]
mod precision;
#[path = "ternary_discrete/replay.rs"]
mod replay;
#[path = "ternary_discrete/signal.rs"]
mod signal;
#[path = "ternary_discrete/state.rs"]
mod state;
#[path = "ternary_discrete/stream.rs"]
mod stream;

use credit::Credit;
use model::{Example, Model};
use numeric::Rng;
use serde_json::{Value, json};
use state::{Optimizer, Stats};
use std::{path::Path, time::Instant};

fn evaluate(m: &Model, eval: &[Example]) -> Value {
    let mut correct = 0;
    let mut loss = 0i128;
    for x in eval {
        let a = m.forward(x);
        loss += m.loss_from(x, &a);
        let best = (1..m.outputs).fold(0, |b, k| if a.output[k] > a.output[b] { k } else { b });
        correct += usize::from(best == x.label);
    }
    let hash = blake3::hash(&m.trits.iter().map(|&t| t as u8).collect::<Vec<_>>());
    json!({"count":eval.len(), "correct":correct, "loss_sum":loss, "model":hash.to_hex().to_string()})
}

fn training_index(seed: u64, step: u64, n: usize) -> usize {
    let mut sampler = Rng(seed
        .wrapping_add(step.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .max(1));
    sampler.below(n as u64) as usize
}

#[derive(Clone, Copy)]
struct Schedule {
    steps: u64,
    terminal_only: bool,
}

impl Schedule {
    fn at(self, step: u64) -> bool {
        step == self.steps || (!self.terminal_only && step.is_multiple_of(5000))
    }
}

// Kept in sync with the frozen protocol and checked by the external runner.
fn frozen(arm: &str, param: u32) -> bool {
    matches!(
        (arm, param),
        ("salt/cost@6", 3)
            | ("salt/master@12", 4)
            | ("salt/ste16@wide", 5)
            | ("salt/master@6", 4)
            | ("salt/ste16@6", 4)
            | ("float/sgd", 6)
            | ("int8/shift", 3)
    )
}

fn run_planes(
    mut network: planes::Planes,
    teacher: Option<Vec<f32>>,
    train: &[Example],
    eval: &[Example],
    seed: u64,
    schedule: Schedule,
) -> Value {
    let steps = schedule.steps;
    let mut curve = Vec::new();
    if schedule.at(0) {
        curve.push(json!({"at":0,"eval":network.evaluate(eval)}));
    }
    let mut begin = Instant::now();
    let mut elapsed = std::time::Duration::ZERO;
    for step in 0..steps {
        let x = &train[training_index(seed, step, train.len())];
        let hint = teacher.as_ref().map(|w| controls::targets(w, x));
        network.step_with_hint(x, step, hint.as_deref());
        if schedule.at(step + 1) {
            elapsed += begin.elapsed();
            let stats = network.stats();
            curve.push(json!({"at":step+1,"eval":network.evaluate(eval),"changes":stats["changes"],
                "reversals":stats["reversals"],"state_bytes":stats["state_bytes"],"precision":stats["precision"],"train_us":elapsed.as_micros()}));
            begin = Instant::now();
        }
    }
    let mut report = network.stats();
    report["curve"] = json!(curve);
    report["train_us"] = json!(elapsed.as_micros());
    report
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [mode, root, out, seed, steps] = args.as_slice()
        && mode == "--finite-replay"
    {
        return replay::export(root, out, seed, steps);
    }
    if let [mode, root, dir, arm, seed, stage] = args.as_slice()
        && mode == "--locked-levels"
    {
        return levels::locked_run(root, dir, arm, seed, stage);
    }
    if let [mode, root, arm, shift, seed] = args.as_slice()
        && mode == "--levels"
    {
        return levels::run(root, arm, shift, seed);
    }
    if let [mode, root, arm, seed] = args.as_slice()
        && mode == "--p2-state"
    {
        return precision::run(root, arm, seed);
    }
    let [dir, arm, param, seed, stage] = &args[..] else {
        return Err("usage: ternary_discrete IDX_DIR ARM PARAM SEED tune|paired|frozen".into());
    };
    let seed = seed.parse::<u64>().map_err(|_| "bad seed")?;
    let param = param.parse::<u32>().map_err(|_| "bad parameter")?;
    let dir = Path::new(dir);
    let all = model::mnist(
        &dir.join("train-images-idx3-ubyte"),
        &dir.join("train-labels-idx1-ubyte"),
    )?;
    if all.len() != 60_000 {
        return Err("expected training IDX, 60000 records".into());
    }
    let (train, valid) = all.split_at(55_000);
    let test;
    let (steps, eval) = match (stage.as_str(), seed) {
        ("frozen", 1..=5) if frozen(arm, param) => {
            test = model::mnist(
                &dir.join("t10k-images-idx3-ubyte"),
                &dir.join("t10k-labels-idx1-ubyte"),
            )?;
            if test.len() != 10000 {
                return Err("expected 10000 independent examples".into());
            }
            (20000u64, test.as_slice())
        }
        ("tune", 101) => (10_000u64, &valid[..1000]),
        ("paired", 1..=5) => (20_000u64, &valid[1000..]),
        _ => return Err("inconsistent split and seed".into()),
    };
    let schedule = Schedule {
        steps,
        terminal_only: stage == "frozen",
    };
    let mut m = Model::new(784, 128, 10, &mut Rng(seed));
    let (base, scale) = if let Some((base, tag)) = arm.split_once('@') {
        if !matches!(base, "salt/cost" | "salt/master" | "salt/ste16") {
            return Err("scale sweeps require a matched P2 arm".into());
        }
        (base, Some(signal::Scale::parse(tag)?))
    } else {
        (arm.as_str(), None)
    };
    if matches!(
        base,
        "salt/one"
            | "salt/two"
            | "salt/grow"
            | "salt/output"
            | "salt/cost"
            | "salt/ste16"
            | "salt/master"
            | "salt/master-output"
            | "salt/hints"
            | "salt/a8"
            | "salt/a4"
            | "salt/e8"
            | "salt/e4"
            | "salt/a8e8"
            | "salt/a4e4"
            | "salt/scale"
            | "salt/scale8"
            | "salt/hyst"
            | "salt/hyst8"
            | "int8/shift"
            | "float/sgd"
    ) {
        if param > 16 {
            return Err("bad shift".into());
        }
        let weights = m.trits.len();
        let mut report = if matches!(arm.as_str(), "int8/shift" | "float/sgd") {
            controls::run(m, train, eval, arm, param, seed, schedule)
        } else {
            let begin = Instant::now();
            let teacher = (arm == "salt/hints").then(|| controls::teacher(&m, train, seed, 20_000));
            let setup = begin.elapsed().as_micros();
            let mut network = planes::Planes::new(m, base, param, steps);
            if let Some(scale) = scale {
                network.set_scale(scale);
            }
            let mut r = run_planes(network, teacher, train, eval, seed, schedule);
            if arm == "salt/hints" {
                r["teacher_bytes"] = json!(weights * 4);
                r["teacher_train_us"] = json!(setup);
                r["teacher_steps"] = json!(20_000);
            }
            r["signal"] = json!(match base {
                "salt/master" | "salt/master-output" => "STE float master",
                "salt/ste16" => "STE integer carry",
                "salt/hints" => "integer edges with teacher logits",
                _ => "RawEdge",
            });
            r
        };
        report["arm"] = json!(arm);
        report["param"] = json!(param);
        report["seed"] = json!(seed);
        report["stage"] = json!(stage);
        report["weights"] = json!(weights);
        report["steps"] = json!(steps);
        println!("{report}");
        return Ok(());
    }
    let (signal, mut optimizer) = Optimizer::new(arm, param, &mut m, seed)?;
    let mut stats = Stats::new(m.trits.len());
    let mut g = if matches!(optimizer, Optimizer::Stream(_)) {
        Vec::new()
    } else {
        vec![0; m.trits.len()]
    };
    let mut curve = vec![json!({"at":0,"eval":evaluate(&m, eval)})];
    let mut begin = Instant::now();
    let mut elapsed = std::time::Duration::ZERO;
    for step in 0..steps {
        let i = training_index(seed, step, train.len());
        if let Optimizer::Stream(s) = &mut optimizer {
            s.step(&mut m, &train[i], &mut stats);
        } else {
            signal.fill(&m, &train[i], &mut g);
            optimizer.update(&mut m, &g, &mut stats);
        }
        if (step + 1) % 5000 == 0 {
            elapsed += begin.elapsed();
            m.validate()?;
            curve.push(
                json!({"at":step+1,"eval":evaluate(&m,eval),"changes":stats.changes,
                "reversals":stats.reversals, "train_us":elapsed.as_micros()}),
            );
            begin = Instant::now();
        }
    }
    let (pixels, adjustments) = if let Optimizer::Stream(s) = &optimizer {
        (s.scratch_bytes(), s.adjustments)
    } else {
        (0, 0)
    };
    println!(
        "{}",
        json!({"arm":arm, "param":param,"seed":seed,"stage":stage,"steps":steps,
        "weights":m.trits.len(), "state_bytes":optimizer.bytes(), "signal":format!("{signal:?}"),
        "pixels_bytes":pixels,"adjustments":adjustments,"lost_tail":stats.lost_tail,
        "scratch_credit_bytes":std::mem::size_of_val(g.as_slice()),
        "instrumentation_bytes":stats.last.len(), "curve":curve, "train_us":elapsed.as_micros(),
        "nonzero":stats.nonzero,"underflow":stats.underflow,"saturated":stats.saturated,
        "changes":stats.changes,"reversals":stats.reversals,"jumps":stats.jumps})
    );
    Ok(())
}

#[test]
fn independent_split_is_terminal_and_locked() {
    let schedule = Schedule {
        steps: 20000,
        terminal_only: true,
    };
    assert_eq!(
        (0..=20000).filter(|&s| schedule.at(s)).collect::<Vec<_>>(),
        [20000]
    );
    assert!(frozen("salt/cost@6", 3));
    assert!(!frozen("salt/cost@6", 4));
    assert!(!frozen("salt/cost@12", 3));
    assert!(!frozen("salt/hints", 4));
    let validation = Schedule {
        terminal_only: false,
        ..schedule
    };
    assert_eq!((0..=20000).filter(|&s| validation.at(s)).count(), 5);
}
