//! Reproduce the frozen P2 trajectory with only two evidence words per edge.
//! Export lab fixtures in scratch. These are not TOPT checkpoints.
use super::bank::{self, COUNT, HIDDEN, INPUTS, OUTPUTS, SPLIT};
use super::{Example, Model, Rng, model, planes::Planes, signal::Scale, training_index};
use serde_json::json;
use std::path::Path;
use std::time::{Duration, Instant};

fn advance(bank: &mut [u32], x: &Example) -> ([i32; HIDDEN], [i32; OUTPUTS]) {
    let (first, second) = bank.split_at_mut(SPLIT);
    let mut raw = [0; HIDDEN];
    for (dst, row) in raw.iter_mut().zip(first.as_chunks::<INPUTS>().0) {
        *dst = row
            .iter()
            .zip(&x.pixels)
            .map(|(&word, &pixel)| bank::weight(word) * i32::from(pixel))
            .sum();
    }
    let mut err = [0; OUTPUTS];
    for (dst, row) in err.iter_mut().zip(second.as_chunks::<HIDDEN>().0) {
        *dst = row
            .iter()
            .zip(raw)
            .map(|(&word, v)| bank::weight(word) * bank::activation(v))
            .sum();
    }
    err[x.label] -= 1536;
    for (j, row) in first.as_chunks_mut::<INPUTS>().0.iter_mut().enumerate() {
        if raw[j] < 3 {
            continue;
        }
        let mut linear = 0;
        let mut square = 0;
        for (k, w) in second.as_chunks::<HIDDEN>().0.iter().enumerate() {
            let y = bank::weight(w[j]);
            linear += 2 * err[k] * y;
            square += y * y;
        }
        for (slot, &v) in row.iter_mut().zip(&x.pixels) {
            if v != 0 {
                *slot = bank::hidden(*slot, v, raw[j], linear, square);
            }
        }
    }
    for (row, e) in second.as_chunks_mut::<HIDDEN>().0.iter_mut().zip(err) {
        for (slot, v) in row.iter_mut().zip(raw) {
            *slot = bank::output(*slot, v, e);
        }
    }
    (raw, err)
}

fn encoded(bank: &[u32]) -> Vec<u8> {
    bank.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn decoded(bits: &[u8]) -> Result<Vec<u32>, String> {
    if bits.len() != 4 * COUNT {
        return Err("wrong evidence length".into());
    }
    let mut bank = vec![];
    for bytes in bits.as_chunks::<4>().0 {
        let word = u32::from_le_bytes(*bytes);
        if word as i16 == i16::MIN || (word >> 16) as i16 == i16::MIN {
            return Err("reserved minimum evidence".into());
        }
        bank.push(word);
    }
    Ok(bank)
}

pub(super) fn export(root: &str, output: &str, seed: &str, steps: &str) -> Result<(), String> {
    let seed = seed.parse::<u64>().map_err(|_| "invalid replay seed")?;
    let steps = steps.parse::<u64>().map_err(|_| "invalid replay length")?;
    if !(1..=5).contains(&seed) || !(1..=20000).contains(&steps) {
        return Err("invalid finite replay seed or steps".into());
    }
    let dir = Path::new(root);
    let out = Path::new(output);
    let all = model::mnist(
        &dir.join("train-images-idx3-ubyte"),
        &dir.join("train-labels-idx1-ubyte"),
    )?;
    if all.len() != 60000 {
        return Err("expected 60000 training images".into());
    }
    let train = &all[..55000];
    let m = Model::new(INPUTS, HIDDEN, OUTPUTS, &mut Rng(seed));
    let mut reference = Planes::new(m, "salt/cost", 3, 20000);
    reference.set_scale(Scale::Fixed(6));
    let mut bank = reference.pairs()?;
    let mut expected = vec![0u32; COUNT];
    std::fs::create_dir(out).map_err(|e| e.to_string())?;
    let write =
        |name: &str, bytes: &[u8]| std::fs::write(out.join(name), bytes).map_err(|e| e.to_string());
    write("bank-0.bin", &encoded(&bank))?;
    let mut pixels = Vec::with_capacity(steps as usize * INPUTS);
    let mut labels = Vec::with_capacity(steps as usize);
    let mut checkpoints = vec![0];
    let mut elapsed = [Duration::ZERO; 2];
    for step in 0..steps {
        let x = &train[training_index(seed, step, train.len())];
        pixels.extend_from_slice(&x.pixels);
        labels.push(x.label as u8);
        let mut stats = None;
        for side in [step % 2, 1 - step % 2] {
            let start = Instant::now();
            if side == 0 {
                reference.step_with_hint(x, step, None);
            } else {
                stats = Some(advance(&mut bank, x));
            }
            elapsed[side as usize] += start.elapsed();
        }
        reference.write_pairs(&mut expected)?;
        if bank != expected {
            let i = bank
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap();
            return Err(format!(
                "bank mismatch at step {} word {i}: {:08x} != {:08x}",
                step + 1,
                bank[i],
                expected[i]
            ));
        }
        let n = step + 1;
        if n == steps || n.is_power_of_two() || n.is_multiple_of(5000) {
            checkpoints.push(n);
            let (raw, err) = stats.unwrap();
            let state = encoded(&bank);
            write(&format!("bank-{n}.bin"), &state)?;
            write(
                &format!("raw-{n}.bin"),
                &raw.into_iter()
                    .chain(err)
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?;
            // Continue from a serialized bank with no other model data.
            bank = decoded(&state)?;
        }
    }
    write("pixels.bin", &pixels)?;
    write("labels.bin", &labels)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(
        &bank
            .iter()
            .map(|&w| bank::weight(w) as u8)
            .collect::<Vec<_>>(),
    );
    hasher.update(&[0]);
    hasher.update(&6i64.to_le_bytes());
    let report = json!({"seed":seed,"steps":steps,"checkpoints":checkpoints,"model":hasher.finalize().to_hex().to_string(),
        "bank":blake3::hash(&encoded(&bank)).to_hex().to_string(),"state_bytes":bank.len()*4,
        "reference_us":elapsed[0].as_micros(),"compact_us":elapsed[1].as_micros(),
        "verified_words":steps*COUNT as u64,"reference":reference.stats()});
    write("replay.json", report.to_string().as_bytes())?;
    println!("{report}");
    Ok(())
}

#[test]
fn no_master_replay_matches_the_frozen_rule_after_every_update() {
    let mut rng = Rng(904);
    let m = Model::new(INPUTS, HIDDEN, OUTPUTS, &mut rng);
    let mut reference = Planes::new(m, "salt/cost", 3, 20000);
    reference.set_scale(Scale::Fixed(6));
    let mut bank = reference.pairs().unwrap();
    for step in 0..18 {
        let x = Example {
            pixels: (0..INPUTS)
                .map(|_| match step {
                    0 => 0,
                    1 => 255,
                    _ => rng.below(256) as u8,
                })
                .collect(),
            label: step as usize % OUTPUTS,
        };
        advance(&mut bank, &x);
        reference.step_with_hint(&x, step, None);
        assert_eq!(bank, reference.pairs().unwrap());
        bank = decoded(&encoded(&bank)).unwrap();
    }
    let mut state = encoded(&bank);
    assert!(decoded(&state[..state.len() - 1]).is_err());
    state[2..4].copy_from_slice(&i16::MIN.to_le_bytes());
    assert!(decoded(&state).is_err());
}

#[test]
fn every_single_bank_value_decodes_to_the_correct_digit() {
    for amount in -32767..=32767i32 {
        let code = amount as u16 as u32;
        let expected = i32::from(super::state::trit(i64::from(amount), 512));
        assert_eq!(bank::weight(code), expected * 3);
        assert_eq!(bank::weight(code << 16), expected);
        assert_eq!(bank::weight(code | code << 16), expected * 4);
    }
}
