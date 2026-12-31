//! Real-device diagnostic. Run only under the GPU admission guard.
#![cfg(feature = "qwen4-long")]
use std::{collections::HashSet, path::Path, time::Instant};
use tritium_nn::{Qwen4ResidentLoadOptions, Qwen4TernaryResident, Tokenizer};

fn best(row: &[f32]) -> usize {
    assert!(row.iter().all(|x| x.is_finite()));
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}
fn distribution(row: &[f32]) -> Vec<f64> {
    let m = f64::from(row[best(row)]);
    let mut y: Vec<_> = row.iter().map(|&x| (f64::from(x) - m).exp()).collect();
    let sum = y.iter().sum::<f64>();
    for v in &mut y {
        *v /= sum;
    }
    y
}

#[test]
#[ignore = "requires an admitted RTX 4090 and complete checkpoint"]
fn qsa_prefix_and_kv() {
    let path = std::env::var("Q").unwrap();
    let assets = tritium_serve::qwen4::open(Path::new(&path), None, None).unwrap();
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: 32768,
        capture_layers: false,
        layers: None,
    };
    let mut model =
        Qwen4TernaryResident::load_qsa(&assets.checkpoint, &cuda, Some(assets.table), &options)
            .unwrap();
    for (case, text) in [
        ("repeat", " hello".repeat(4200)),
        ("rust", include_str!("../src/qwen4/resident.rs").to_owned()),
        (
            "prose",
            include_str!("../../../docs/serving/engine-contract.md").repeat(2),
        ),
    ] {
        let tokens = assets.tokenizer.encode(&text).unwrap();
        let (prefix, suffix) = tokens.split_at(4097);
        let suffix = &suffix[..32];
        let mut reference: Option<Vec<Vec<f32>>> = None;
        for chunk in [256, 128, 64] {
            model.reset().unwrap();
            model.executor_mut().set_prefill_chunk(chunk);
            let t = Instant::now();
            model.feed_batch(prefix).unwrap();
            let state = model.executor_mut().export_sequence().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1000.;
            let logits: Vec<_> = suffix
                .iter()
                .map(|&id| model.step_logits(id).unwrap())
                .collect();
            let mut hash = blake3::Hasher::new();
            for v in logits.iter().flatten() {
                hash.update(&v.to_le_bytes());
            }
            println!("digest {case} {chunk} {}", hash.finalize());
            if let Some(old) = &reference {
                assert!(old == &logits, "chunk mismatch");
            }
            println!(
                "chunk {case} {chunk} prefill_and_export_ms={ms:.2} bytes={}",
                state.len()
            );
            if chunk != 256 {
                continue;
            }
            model.restore_sequence(prefix, &state).unwrap();
            let mut previous = HashSet::new();
            let (mut hits, mut reads) = (0, 0);
            for (&token, want) in suffix.iter().zip(&logits) {
                let got = model.step_logits(token).unwrap();
                assert!(
                    got.iter()
                        .zip(want)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                let selected = model.executor().last_sparse_selection().unwrap();
                let keys: HashSet<_> = selected.iter().copied().collect();
                assert_eq!(keys.len(), selected.len());
                assert!(
                    keys.iter()
                        .all(|&k| k >= 0 && (k as usize) < model.position())
                );
                if !previous.is_empty() {
                    hits += keys.intersection(&previous).count();
                    reads += keys.len();
                }
                previous = keys;
            }
            println!("reuse {case} {hits}/{reads}");
            for bits in [8, 4] {
                model.restore_sequence(prefix, &state).unwrap();
                model.executor_mut().round_kv_probe(bits).unwrap();
                let mut kl = 0.;
                let mut same = 0;
                for (&token, want) in suffix.iter().zip(&logits) {
                    let got = model.step_logits(token).unwrap();
                    same += usize::from(best(&got) == best(want));
                    kl += distribution(want)
                        .into_iter()
                        .zip(distribution(&got))
                        .filter(|(p, _)| *p > 0.)
                        .map(|(p, q)| p * (p / q).ln())
                        .sum::<f64>();
                }
                println!("kv {case} {bits} same={same}/32 mean_kl={:.7}", kl / 32.);
            }
            reference = Some(logits);
        }
        model.reset().unwrap();
        model.executor_mut().set_prefill_chunk(256);
        model.feed_batch(&prefix[..3841]).unwrap();
        let (phases, total) = model.profile_prefill(&prefix[3841..]).unwrap();
        println!("profile {case} {total} {phases:?}");
    }
}
