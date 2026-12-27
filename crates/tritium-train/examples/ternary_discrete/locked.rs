//! Locked replication. Only the scoring mode can open a test split.
use super::{Bin, Carry, Counters, Network, Pair, Rule, model, training_index};
use serde_json::json;
use std::{fs, io::Write, path::Path, time::Instant};

fn train<R: Rule>(
    root: &Path,
    dir: &Path,
    arm: &str,
    rates: [u32; 2],
    seed: u64,
) -> Result<(), String> {
    let data = model::mnist(
        &root.join("train-images-idx3-ubyte"),
        &root.join("train-labels-idx1-ubyte"),
    )?;
    if data.len() != 60_000 {
        return Err("expected 60000 training examples".into());
    }
    let train = &data[..55_000];
    let mut net = Network::<R>::new(seed);
    let mut stats = Counters::new();
    let init = net.evaluate(&[]);
    let mut elapsed = std::time::Duration::ZERO;
    for start in [0, 10_000] {
        let now = Instant::now();
        for step in start..start + 10_000 {
            let x = &train[training_index(seed, step, train.len())];
            net.step(x, rates, &mut stats);
        }
        elapsed += now.elapsed();
        if start == 0 {
            let bytes = net.bytes();
            drop(net);
            net = Network::read(&bytes)?;
            if bytes != net.bytes() {
                return Err("restart changed the bank".into());
            }
        }
    }
    let bytes = net.bytes();
    let weights = net
        .words
        .iter()
        .map(|&w| R::level(w) as u8)
        .collect::<Vec<_>>();
    fs::create_dir(dir).map_err(|e| e.to_string())?;
    for (name, raw) in [("bank.bin", &bytes), ("weights.bin", &weights)] {
        fs::File::create_new(dir.join(name))
            .and_then(|mut f| f.write_all(raw))
            .map_err(|e| e.to_string())?;
    }
    let identity = net.evaluate(&[]);
    println!(
        "{}",
        json!({"arm":arm,"seed":seed,"shift":rates,"steps":20000,"train_us":elapsed.as_micros(),
        "initial":init["model"],"model":identity["model"],"bank":identity["bank"],"state_bytes":bytes.len(),
        "stats":stats.summary(),"numerator_reversals":stats.numerator.reversals})
    );
    Ok(())
}

fn score<R: Rule>(root: &Path, dir: &Path, arm: &str, seed: u64) -> Result<(), String> {
    let bytes = fs::read(dir.join("bank.bin")).map_err(|e| e.to_string())?;
    let net = Network::<R>::read(&bytes)?;
    let weights = fs::read(dir.join("weights.bin")).map_err(|e| e.to_string())?;
    if net.words.iter().map(|&w| R::level(w) as u8).ne(weights) {
        return Err("deployed model differs from the bank".into());
    }
    let eval = model::mnist(
        &root.join("t10k-images-idx3-ubyte"),
        &root.join("t10k-labels-idx1-ubyte"),
    )?;
    if eval.len() != 10_000 {
        return Err("expected 10000 test examples".into());
    }
    let mut predictions = Vec::with_capacity(eval.len());
    let point = net.score(&eval, |id| predictions.push(id as u8));
    println!(
        "{}",
        json!({"arm":arm,"seed":seed,"eval":point,"predictions":predictions})
    );
    Ok(())
}

pub(crate) fn run(root: &str, dir: &str, arm: &str, seed: &str, mode: &str) -> Result<(), String> {
    let seed = seed.parse::<u64>().map_err(|_| "bad seed")?;
    if !(1..=15).contains(&seed) {
        return Err("unregistered seed".into());
    }
    let (root, dir) = (Path::new(root), Path::new(dir));
    // Fixed before test evaluation. There is deliberately no shift argument.
    match arm {
        "bin" => stage::<Bin<false>>(root, dir, arm, [6, 7], seed, mode),
        "probe8" => stage::<Pair<false, false, 8>>(root, dir, arm, [7, 7], seed, mode),
        "ste" => stage::<Carry<true>>(root, dir, arm, [1, 1], seed, mode),
        "carry" => stage::<Carry<false>>(root, dir, arm, [1, 1], seed, mode),
        _ => Err("unregistered method".into()),
    }
}

fn stage<R: Rule>(
    root: &Path,
    dir: &Path,
    arm: &str,
    rates: [u32; 2],
    seed: u64,
    mode: &str,
) -> Result<(), String> {
    match mode {
        "train" => train::<R>(root, dir, arm, rates, seed),
        "score" => score::<R>(root, dir, arm, seed),
        _ => Err("expected train or score".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{COUNT, Example};
    use super::*;

    #[test]
    fn reject_unregistered_options_before_opening_files() {
        for (arm, seed, stage, problem) in [
            ("bin_keep", "1", "score", "unregistered method"),
            ("bin", "101", "train", "unregistered seed"),
            ("ste", "0", "score", "unregistered seed"),
            ("probe8", "16", "score", "unregistered seed"),
            ("bin", "2", "tune", "expected train or score"),
        ] {
            assert_eq!(
                run("missing", "out", arm, seed, stage).unwrap_err(),
                problem
            );
        }
    }

    #[test]
    fn prediction_trace_preserves_original_loss_and_first_ties() {
        let net =
            Network::<Bin<false>>::read(&Bin::<false>::initial(0).to_le_bytes().repeat(COUNT))
                .unwrap();
        let samples = [
            Example {
                pixels: vec![0; 784],
                label: 1,
            },
            Example {
                pixels: vec![255; 784],
                label: 0,
            },
        ];
        let mut ids = Vec::new();
        let scored = net.score(&samples, |k| ids.push(k));
        assert_eq!(ids, [0, 0]);
        assert_eq!(scored["loss_sum"], 2 * 256 * 256);
        assert_eq!(scored["correct"], 1);
        assert_eq!(scored, net.evaluate(&samples));
    }
}
