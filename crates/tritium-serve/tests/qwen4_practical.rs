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

#[test]
#[ignore = "exclusive GPU, QSA verifier and optional compact MTP draft"]
fn indexed_rollback() {
    let assets =
        tritium_serve::qwen4::open(Path::new(&std::env::var("Q").unwrap()), None, None).unwrap();
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: std::env::var("CTX").map_or(8192, |s| s.parse().unwrap()),
        capture_layers: false,
        layers: None,
    };
    let mut model =
        Qwen4TernaryResident::load_qsa(&assets.checkpoint, &cuda, Some(assets.table), &options)
            .unwrap();
    let tokens = assets
        .tokenizer
        .encode(include_str!("../src/qwen4/resident.rs"))
        .unwrap();
    let prefix = &tokens[..4095];
    model.feed_batch(prefix).unwrap();
    let mut current = tokens[4095];
    let mut reference = vec![];
    for _ in 0..40 {
        let logits = model.step_logits(current).unwrap();
        current = best(&logits) as u32;
        reference.push((current, logits));
    }
    for keep in 1..=4 {
        model.reset().unwrap();
        model.feed_batch(prefix).unwrap();
        let mut input = [tokens[4095], reference[0].0, reference[1].0, reference[2].0];
        if keep < 4 {
            input[keep] = (input[keep] + 1) % 10000;
        }
        let got = model.verify_mtp(&input).unwrap();
        assert_eq!(
            got,
            reference[..keep].iter().map(|r| r.0).collect::<Vec<_>>()
        );
        assert_eq!(model.position(), 4095 + keep);
        for i in keep..keep + 8 {
            let out = model.step_logits(reference[i - 1].0).unwrap();
            assert!(
                out.iter()
                    .zip(&reference[i].1)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "keep={keep} at {i}"
            );
        }
        println!("rollback keep={keep} passed");
    }
    if let Ok(draft) = std::env::var("QKV_DRAFT") {
        model.reset().unwrap();
        model
            .attach_mtp(
                &cuda,
                Path::new(&draft),
                Some(Path::new(&std::env::var("QKV_COMPACT").unwrap())),
            )
            .unwrap();
        let mut pending = vec![model.prefill_mtp(&tokens[..4096]).unwrap()];
        let mut seen = 0;
        while seen < 32 {
            for &id in &pending {
                assert_eq!(id, reference[seen].0);
                seen += 1;
            }
            let mut chain = vec![*pending.last().unwrap()];
            chain.extend(model.executor_mut().mtp_propose(&pending, 3).unwrap());
            pending = model.verify_mtp(&chain).unwrap();
        }
        println!("draft parity {seen} tokens");
    }
}

/// Cross-process probe for cache formats and schedules. Never saves prompts
/// or logits. The selected cache and stream mode are set before model load.
#[test]
#[ignore = "exclusive GPU, QSA cache comparison"]
fn cache_logits() {
    let assets =
        tritium_serve::qwen4::open(Path::new(&std::env::var("Q").unwrap()), None, None).unwrap();
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: std::env::var("CTX").unwrap().parse().unwrap(),
        capture_layers: false,
        layers: None,
    };
    let mut model =
        Qwen4TernaryResident::load_qsa(&assets.checkpoint, &cuda, Some(assets.table), &options)
            .unwrap();
    println!("initial_kv {}", model.executor().kv_device_bytes());
    for text in [
        include_str!("../src/qwen4/resident.rs"),
        include_str!("../../../docs/serving/engine-contract.md"),
    ] {
        let long = std::env::var("QKV_LONG").as_deref() == Ok("1");
        let tokens = assets
            .tokenizer
            .encode(&text.repeat(if long { 6 } else { 1 }))
            .unwrap();
        for n in if long { [8193, 16385] } else { [2049, 4097] } {
            model.reset().unwrap();
            let prefill = Instant::now();
            model.feed_batch(&tokens[..n]).unwrap();
            // Synchronize with a real prediction before timing the remaining rows.
            let mut decode = Instant::now();
            println!("backed {n} {}", model.executor().kv_device_bytes());
            let mut hash = blake3::Hasher::new();
            let mut top = Vec::new();
            let mut nll = 0.;
            for pair in tokens[n..n + 33].windows(2) {
                let row = model.step_logits(pair[0]).unwrap();
                if top.is_empty() {
                    println!("prefix_ms {n} {}", prefill.elapsed().as_secs_f64() * 1000.);
                    decode = Instant::now();
                }
                top.push(best(&row));
                nll -= distribution(&row)[pair[1] as usize].ln();
                for v in row {
                    hash.update(&v.to_le_bytes());
                }
            }
            println!("suffix_ms {n} {}", decode.elapsed().as_secs_f64() * 1000.);
            assert!(nll.is_finite());
            println!("cache {n} {} {} {:?}", hash.finalize(), nll / 32., top);
        }
    }
}

/// Fixed token-ID comparison. Keep the same-Q8 host arm distinct from CUDA
/// ternary execution. Initialization and first decision are outside decode.
#[test]
#[ignore = "local Qwen4 comparison fixture"]
fn paired_generation() {
    let prompt = [760, 6511, 314, 9338, 369];
    let count = std::env::var("QKV_NEW").map_or(16, |v| v.parse::<usize>().unwrap());
    assert!((2..=2048 - prompt.len()).contains(&count));
    let load = Instant::now();
    let mut ids = Vec::new();
    let start;
    if let Ok(first) = std::env::var("QKV_GGUF") {
        use tritium_nn::Qwen4MoeGgufLanguageModel as Model;
        let splits = Model::split_paths(Path::new(&first)).unwrap();
        let config = std::fs::read_to_string(std::env::var("QKV_CONFIG").unwrap()).unwrap();
        let model =
            Model::load(&splits, &config, Box::new(tritium_cpu::CpuBackend::new())).unwrap();
        let mut cache = model.runner().new_cache(2048).unwrap();
        println!("Q8 host load {:?}", load.elapsed());
        let row = model.runner().forward_last(&prompt, &mut cache).unwrap();
        ids.push(best(&row) as u32);
        start = Instant::now();
        for _ in 1..count {
            let row = model
                .runner()
                .forward_last(&ids[ids.len() - 1..], &mut cache)
                .unwrap();
            ids.push(best(&row) as u32);
        }
    } else {
        let assets =
            tritium_serve::qwen4::open(Path::new(&std::env::var("Q").unwrap()), None, None)
                .unwrap();
        let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
        let options = Qwen4ResidentLoadOptions {
            max_context: 2048,
            capture_layers: false,
            layers: None,
        };
        let mut model =
            Qwen4TernaryResident::load(&assets.checkpoint, &cuda, Some(assets.table), &options)
                .unwrap();
        model.executor_mut().prepare_serving_graphs().unwrap();
        println!("ternary CUDA load {:?}", load.elapsed());
        ids.push(model.prefill(&prompt).unwrap());
        start = Instant::now();
        for _ in 1..count {
            ids.push(model.step(*ids.last().unwrap()).unwrap());
        }
    }
    println!(
        "paired {:?} seconds={} ids={ids:?}",
        prompt,
        start.elapsed().as_secs_f64()
    );
}

#[test]
#[ignore = "exclusive GPU, elastic growth across a live decode boundary"]
fn grow_in_place() {
    let assets =
        tritium_serve::qwen4::open(Path::new(&std::env::var("Q").unwrap()), None, None).unwrap();
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: 131072,
        capture_layers: false,
        layers: None,
    };
    let mut model =
        Qwen4TernaryResident::load_qsa(&assets.checkpoint, &cuda, Some(assets.table), &options)
            .unwrap();
    model.executor_mut().prepare_serving_graphs().unwrap();
    assert_eq!(model.executor().kv_device_bytes(), 0);
    let tokens = assets
        .tokenizer
        .encode(include_str!("../src/qwen4/resident.rs"))
        .unwrap();
    model.feed_batch(&tokens[..2048]).unwrap();
    let before = model.executor().kv_device_bytes();
    let mut answers = vec![];
    for &t in &tokens[2048..2056] {
        answers.push(model.step(t).unwrap());
    }
    let after = model.executor().kv_device_bytes();
    println!("decode growth {before} -> {after}");
    assert_eq!(model.executor_mut().trim_kv(0).unwrap(), 0);
    assert!(model.executor_mut().admit_kv(131072, usize::MAX).is_err());
    assert_eq!(model.executor().kv_device_bytes(), after);
    assert!(after > before);
    model.reset().unwrap();
    model.feed_batch(&tokens[..2048]).unwrap();
    for (&t, want) in tokens[2048..2056].iter().zip(answers) {
        assert_eq!(model.step(t).unwrap(), want);
    }
    assert_eq!(after, model.executor().kv_device_bytes());
    model.reset().unwrap();
    let dropped = model.executor_mut().trim_kv(0).unwrap();
    assert_eq!(model.executor().kv_device_bytes(), 0);
    println!("reclaimed manually {dropped} after reset");
    model.feed_batch(&tokens[..2048]).unwrap();
    assert_eq!(model.executor().kv_device_bytes(), before);
}

#[test]
#[ignore = "admitted Qwen4 CUDA and compact draft, 16K real prompt"]
fn windowed_long() {
    let assets =
        tritium_serve::qwen4::open(Path::new(&std::env::var("Q").unwrap()), None, None).unwrap();
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: 32768,
        capture_layers: false,
        layers: None,
    };
    let mut model =
        Qwen4TernaryResident::load_qsa(&assets.checkpoint, &cuda, Some(assets.table), &options)
            .unwrap();
    let body = include_str!("../../../docs/serving/engine-contract.md").repeat(5);
    let tokens = assets.tokenizer.encode(&body).unwrap();
    // For the 1024 window run use 16430 to cross the 16th ring boundary
    // during verification, with provisional writes on either side.
    let start = std::env::var("QKV_PREFIX").map_or(16384, |n| n.parse::<usize>().unwrap());
    let prefix = &tokens[..start];
    let mut want = vec![model.prefill(prefix).unwrap()];
    while want.len() < 64 {
        want.push(model.step(*want.last().unwrap()).unwrap());
    }
    model.reset().unwrap();
    model
        .attach_mtp(
            &cuda,
            Path::new(&std::env::var("QKV_DRAFT").unwrap()),
            Some(Path::new(&std::env::var("QKV_COMPACT").unwrap())),
        )
        .unwrap();
    model.executor_mut().prepare_serving_graphs().unwrap();
    let mut proposals = blake3::Hasher::new();
    let bytes = model.executor().draft_kv_bytes();
    println!("draft bytes {bytes}");
    let mut slots = options.max_context;
    if std::env::var("TRITIUM_QWEN4_MTP_RING").as_deref() == Ok("1")
        && let Ok(window) = std::env::var("TRITIUM_QWEN4_MTP_WINDOW")
    {
        slots = slots.min(window.parse::<usize>().unwrap() + 3);
    }
    assert_eq!(bytes, slots * 4096);
    let mut pending = vec![model.prefill_mtp(prefix).unwrap()];
    let (mut seen, mut accepted, mut proposed) = (0, 0, 0);
    loop {
        for &id in &pending {
            assert_eq!(id, want[seen]);
            seen += 1;
        }
        if seen >= 63 {
            break;
        }
        let mut trial = vec![*pending.last().unwrap()];
        trial.extend(
            model
                .executor_mut()
                .mtp_propose(&pending, 3.min(63 - seen))
                .unwrap(),
        );
        proposals.update(&[trial.len() as u8]);
        for token in &trial {
            proposals.update(&token.to_le_bytes());
        }
        proposed += trial.len() - 1;
        pending = model.verify_mtp(&trial).unwrap();
        accepted += pending.len() - 1;
    }
    println!("trial digest {}", proposals.finalize());
    println!("windowed parity {seen} accepted {accepted}/{proposed}");
    assert!(proposed > 0);
}

#[test]
#[ignore = "requires admitted RTX 4090 and Qwen4"]
fn matched_trace() {
    let assets =
        tritium_serve::qwen4::open(Path::new(&std::env::var("Q").unwrap()), None, None).unwrap();
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: 2048,
        capture_layers: false,
        layers: None,
    };
    let mut model =
        Qwen4TernaryResident::load(&assets.checkpoint, &cuda, Some(assets.table), &options)
            .unwrap();
    model.executor_mut().prepare_serving_graphs().unwrap();
    let doc = assets
        .tokenizer
        .encode(include_str!("../../../docs/serving/engine-contract.md"))
        .unwrap();
    let follow = std::env::var("FOLLOW")
        .unwrap()
        .split(',')
        .map(|v| v.trim().parse::<u32>().unwrap())
        .collect::<Vec<_>>();
    for (prompt, targets) in [
        (&[760, 6511, 314, 9338, 369][..], follow.as_slice()),
        (&doc[..256], &doc[256..384]),
    ] {
        println!("trace {prompt:?} {targets:?}");
        let input = &targets[..targets.len() - 1];
        let mut baseline = None;
        for replay in [false, true, true, false] {
            model.reset().unwrap();
            let mut result = vec![model.prefill(prompt).unwrap()];
            let start = Instant::now();
            if replay {
                let (e, p) = model.gather_rows(input).unwrap();
                result.extend(model.executor_mut().replay_rows(&e, &p).unwrap());
            } else {
                for &t in input {
                    result.push(model.step(t).unwrap());
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            assert_eq!(model.position(), prompt.len() + input.len());
            assert_eq!(baseline.get_or_insert_with(|| result.clone()), &result);
            println!(
                "replay {replay} steps {} seconds {elapsed} matches {} ids {result:?}",
                input.len(),
                result.iter().zip(targets).filter(|(a, b)| a == b).count()
            );
        }
        println!(
            "profile {:?}",
            model.profile_step(*targets.last().unwrap()).unwrap()
        );
    }
}

/// Separate free generation from forced inputs. Include the first sample in
/// parity but exclude prefill, graph setup and the continuation probe in time.
#[test]
#[ignore = "admitted 4090, pinned Qwen4 checkpoint and mapped B3 memory"]
fn feedback_parity() {
    let assets =
        tritium_serve::qwen4::open(Path::new(&std::env::var("Q").unwrap()), None, None).unwrap();
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: 2048,
        capture_layers: false,
        layers: None,
    };
    let mut model =
        Qwen4TernaryResident::load(&assets.checkpoint, &cuda, Some(assets.table), &options)
            .unwrap();
    let device = std::env::var("QKV_FEEDBACK").as_deref() == Ok("1");
    let screen = std::env::var_os("TRITIUM_QWEN4_SCREEN").is_some();
    model.executor_mut().prepare_serving_graphs().unwrap();
    if device {
        let start = Instant::now();
        model.prepare_feedback().unwrap();
        println!("feedback setup {:?}", start.elapsed());
    }
    let doc = assets
        .tokenizer
        .encode(include_str!("../../../docs/serving/engine-contract.md"))
        .unwrap();
    for (case, prompt) in [
        ("short", &[760, 6511, 314, 9338, 369][..]),
        ("text", &doc[..256]),
    ] {
        let mut reference = None;
        let modes = match std::env::var("QKV_FIRST").as_deref() {
            Ok("device") if device => ["device", "host", "host", "device", "full"],
            Ok("host") => ["host", "device", "device", "host", "full"],
            _ => ["full", "host", "device", "device", "host"],
        };
        for mode in modes {
            if !device && mode == "device" {
                continue;
            }
            model.reset().unwrap();
            let first = model.prefill(prompt).unwrap();
            let mut ids = vec![first];
            let start = Instant::now();
            if mode == "device" {
                ids.extend(model.feedback_steps(first, 1).unwrap());
                ids.extend(model.feedback_steps(ids[1], 126).unwrap());
            } else {
                for _ in 1..128 {
                    let token = *ids.last().unwrap();
                    let next = if mode == "full" {
                        best(&model.step_logits(token).unwrap()) as u32
                    } else {
                        model.step(token).unwrap()
                    };
                    ids.push(next);
                }
            }
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(model.position(), prompt.len() + 127);
            let tail = model.step_logits(ids[127]).unwrap();
            let mut hash = blake3::Hasher::new();
            for v in tail {
                hash.update(&v.to_le_bytes());
            }
            println!(
                "greedy {case} {mode} seconds={seconds} tail={} ids={ids:?}",
                hash.finalize()
            );
            assert_eq!(
                reference.get_or_insert_with(|| (ids.clone(), hash.finalize())),
                &(ids, hash.finalize())
            );
        }
        if std::env::var_os("QKV_PHASES").is_some() {
            let (ids, _) = reference.as_ref().unwrap();
            model.reset().unwrap();
            model.feed_batch(prompt).unwrap();
            for &id in &ids[..4] {
                let (phases, total) = model.profile_step(id).unwrap();
                println!("phases {case} {total} {phases:?}");
            }
        }
        if screen {
            model.reset().unwrap();
            let mut id = model.prefill(prompt).unwrap();
            let mut counts = Vec::new();
            for _ in 0..16 {
                id = model.step(id).unwrap();
                counts.push(model.executor().refined_rows().unwrap());
            }
            println!("refined {case} {counts:?}");
        }
    }
}
