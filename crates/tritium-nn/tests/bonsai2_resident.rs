//! **Ternary Bonsai 2 27B on the device-resident CUDA executor.**
//!
//! `bonsai2_parity` checks that the host path computes PrismML's function. This
//! runs the same GGUF through the resident executor -- every ternary tensor
//! re-expressed as single-plane SALT V2, the Hadamard basis applied on the device
//! -- and holds it to the same oracle, then to the executor's own invariants:
//!
//! - greedy continuation and top-5 log-probabilities against the llama.cpp oracle,
//!   with the decode rate reported;
//! - batched prefill bit-identical to token-by-token decode;
//! - speculative verification and commit reproducing plain greedy decode.
//!
//! The resident path keeps fp32 activations where the host path quantizes them to
//! int8 per token, so it is compared to the oracle, not to the host path.
//!
//! ```text
//! TRITIUM_BONSAI_GGUF=/mnt/4tb/models/bonsai2-27b/Ternary-Bonsai-2-27B-PQ2_0.gguf \
//! TRITIUM_BONSAI_CONFIG=/mnt/4tb/models/bonsai2-27b/base-config/config.json \
//! TRITIUM_BONSAI_ORACLE=bonsai-oracle.json TRITIUM_BONSAI_PROMPT=760,6511,314,9338,369 \
//!   cargo test -p tritium-nn --release --features cuda --test bonsai2_resident -- \
//!   --ignored --nocapture --test-threads=1
//! ```
#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::Instant;

use tritium_cuda::{CudaBackend, QWEN35_VERIFY_MAX, Qwen35Resident};
use tritium_nn::{Qwen35GgufLanguageModel, attach_dflash_drafter};

fn log_softmax_at(logits: &[f32], index: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
    f64::from(logits[index] - max) - sum.ln()
}

/// The executor's tie rule: the highest index among equal maxima.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, value) in logits.iter().enumerate() {
        if *value >= logits[best] {
            best = i;
        }
    }
    best as u32
}

fn prompt() -> Option<Vec<u32>> {
    Some(
        std::env::var("TRITIUM_BONSAI_PROMPT")
            .ok()?
            .split(',')
            .map(|t| t.trim().parse().expect("prompt token id"))
            .collect(),
    )
}

/// Load the GGUF onto the device, or `None` when the environment is not set.
fn load(max_context: usize) -> Option<Qwen35Resident> {
    let (Ok(gguf), Ok(config)) = (
        std::env::var("TRITIUM_BONSAI_GGUF"),
        std::env::var("TRITIUM_BONSAI_CONFIG"),
    ) else {
        eprintln!("skipping: set TRITIUM_BONSAI_GGUF and TRITIUM_BONSAI_CONFIG");
        return None;
    };
    let cuda = CudaBackend::new(0).expect("cuda device");
    let started = Instant::now();
    let (_, resident) = Qwen35GgufLanguageModel::load_cuda_resident(
        &PathBuf::from(gguf),
        &std::fs::read_to_string(config).expect("read config.json"),
        &cuda,
        max_context,
    )
    .expect("load Bonsai 2 onto the resident executor");
    println!("resident in {:.1}s", started.elapsed().as_secs_f64());
    Some(resident)
}

#[test]
#[ignore = "needs the Ternary Bonsai 2 27B GGUF, a recorded llama.cpp oracle and a CUDA device"]
fn the_resident_executor_matches_the_llama_cpp_reference() {
    let (Some(prompt), Ok(oracle)) = (prompt(), std::env::var("TRITIUM_BONSAI_ORACLE")) else {
        eprintln!("skipping: set TRITIUM_BONSAI_PROMPT and TRITIUM_BONSAI_ORACLE");
        return;
    };
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&oracle).expect("read oracle")).expect("oracle json");
    let want_tokens: Vec<u32> = oracle["tokens"]
        .as_array()
        .expect("oracle tokens")
        .iter()
        .map(|t| t.as_u64().expect("token id") as u32)
        .collect();
    let want_probs = oracle["completion_probabilities"]
        .as_array()
        .expect("oracle probabilities");
    const SPEED_STEPS: usize = 128;
    let Some(mut resident) = load(prompt.len() + want_tokens.len() + SPEED_STEPS + 1) else {
        return;
    };

    let (&last, rest) = prompt.split_last().expect("a prompt");
    if !rest.is_empty() {
        resident.prefill(rest).expect("prefill");
    }
    let mut logits = resident.step_logits(last).expect("first logits");
    let mut got_tokens = Vec::new();
    let mut worst_logprob_gap = 0.0f64;
    for step in 0..want_tokens.len() {
        let token = argmax(&logits);
        if let Some(entries) = want_probs
            .get(step)
            .and_then(|p| p["top_logprobs"].as_array())
        {
            print!("step {step:2}: ours {token:6}  top-5 oracle/ours logprob:");
            for entry in entries {
                let id = entry["id"].as_u64().expect("id") as usize;
                let want = entry["logprob"].as_f64().expect("logprob");
                let got = log_softmax_at(&logits, id);
                worst_logprob_gap = worst_logprob_gap.max((got - want).abs());
                print!("  {id}:{want:.3}/{got:.3}");
            }
            println!();
        }
        got_tokens.push(token);
        if step + 1 < want_tokens.len() {
            logits = resident.step_logits(token).expect("decode step");
        }
    }
    let agree = got_tokens
        .iter()
        .zip(&want_tokens)
        .take_while(|(a, b)| a == b)
        .count();
    println!("oracle: {want_tokens:?}\nours:   {got_tokens:?}");
    println!(
        "greedy prefix agreement {agree}/{}; worst top-5 logprob gap {worst_logprob_gap:.3} nats",
        want_tokens.len()
    );

    // Decode rate on the path a server uses: four bytes back per token.
    let mut token = *got_tokens.last().expect("at least one token");
    token = resident.step(token).expect("warm step");
    let started = Instant::now();
    for _ in 0..SPEED_STEPS - 1 {
        token = resident.step(token).expect("timed step");
    }
    let per_token = started.elapsed().as_secs_f64() / (SPEED_STEPS - 1) as f64;
    println!(
        "plain decode {:.2} ms/token = {:.1} tok/s over {} tokens",
        per_token * 1000.0,
        1.0 / per_token,
        SPEED_STEPS - 1
    );

    assert_eq!(
        got_tokens[0], want_tokens[0],
        "the first greedy token differs: the resident function is not the reference's"
    );
    assert_eq!(
        agree,
        want_tokens.len(),
        "greedy continuation diverges from the reference after {agree} tokens"
    );
    assert!(
        worst_logprob_gap < 0.5,
        "top-5 log-probabilities differ by {worst_logprob_gap:.3} nats from the reference"
    );
}

#[test]
#[ignore = "needs the Ternary Bonsai 2 27B GGUF and a CUDA device"]
fn batched_prefill_is_bit_identical_to_token_by_token() {
    let Some(mut resident) = load(256) else {
        return;
    };
    let mut seed = 0x2545_f491u32;
    let tokens: Vec<u32> = (0..140)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % 150_000
        })
        .collect();
    let decode = [11u32, 2716, 13];
    let mut run = |batched: bool, prompt: &[u32]| {
        // SAFETY: run with `--test-threads=1`; the executor reads these on this
        // thread only.
        unsafe {
            std::env::set_var(
                "TRITIUM_QWEN35_BATCHED_PREFILL",
                if batched { "1" } else { "0" },
            );
            // The bit-identity claim is the multi-row GEMV's, not the tensor cores'.
            std::env::set_var("TRITIUM_QWEN35_TC_PREFILL", "0");
        }
        resident.reset().unwrap();
        let (&last, rest) = prompt.split_last().unwrap();
        if !rest.is_empty() {
            resident.prefill(rest).unwrap();
        }
        let mut rows = vec![resident.step_logits(last).unwrap()];
        for &token in &decode {
            rows.push(resident.step_logits(token).unwrap());
        }
        rows.into_iter()
            .map(|row| row.into_iter().map(f32::to_bits).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    for len in [2usize, 3, 8, 17, 65, 66, 130] {
        let prompt = &tokens[..len];
        let reference = run(false, prompt);
        let batched = run(true, prompt);
        for (step, (a, b)) in reference.iter().zip(&batched).enumerate() {
            let differing = a.iter().zip(b).filter(|(x, y)| x != y).count();
            assert_eq!(
                differing, 0,
                "prompt {len}: {differing} logits differ at step {step}"
            );
        }
        eprintln!(
            "prompt {len:3}: bit-identical over {} rows",
            reference.len()
        );
    }
}

#[test]
#[ignore = "needs the Ternary Bonsai 2 27B GGUF and a CUDA device"]
fn speculative_verification_reproduces_greedy_decode() {
    let Some(prompt) = prompt() else {
        eprintln!("skipping: set TRITIUM_BONSAI_PROMPT");
        return;
    };
    const STEPS: usize = 128;
    let Some(mut resident) = load(prompt.len() + STEPS + QWEN35_VERIFY_MAX + 1) else {
        return;
    };
    resident.reset().unwrap();
    let mut reference = vec![resident.prefill(&prompt).unwrap()];
    let started = Instant::now();
    for _ in 1..STEPS {
        let next = resident.step(*reference.last().unwrap()).unwrap();
        reference.push(next);
    }
    let step_ms = started.elapsed().as_secs_f64() * 1000.0 / (STEPS - 1) as f64;

    for block in [4usize, 8, 16] {
        for corrupt in [false, true] {
            resident.reset().unwrap();
            let mut produced = vec![resident.prefill(&prompt).unwrap()];
            let mut cycles = 0usize;
            let mut verify_ms = 0.0f64;
            while produced.len() < STEPS {
                let at = produced.len();
                // Row 0 is the last produced token; rows 1.. are drafts of what
                // follows it, here the true continuation or a corrupted one.
                let mut rows = vec![produced[at - 1]];
                for offset in 0..block - 1 {
                    let truth = reference.get(at + offset).copied().unwrap_or(13);
                    let wrong = corrupt && (at + offset) % 3 == 0;
                    rows.push(if wrong {
                        truth.wrapping_add(1) % 150_000
                    } else {
                        truth
                    });
                }
                let started = Instant::now();
                let greedy = resident.verify(&rows).unwrap();
                verify_ms += started.elapsed().as_secs_f64() * 1000.0;
                let mut accepted = 0;
                while accepted + 1 < rows.len() && rows[accepted + 1] == greedy[accepted] {
                    accepted += 1;
                }
                resident.commit(accepted + 1).unwrap();
                produced.extend_from_slice(&greedy[..=accepted]);
                cycles += 1;
            }
            produced.truncate(STEPS);
            let divergence = produced.iter().zip(&reference).position(|(a, b)| a != b);
            eprintln!(
                "block {block:2} corrupt {corrupt:5}: {cycles:3} cycles, {:.2} tokens/cycle, \
                 verify {:.2} ms = {:.2} steps ({step_ms:.2} ms/step plain)",
                (STEPS - 1) as f64 / cycles as f64,
                verify_ms / cycles as f64,
                verify_ms / cycles as f64 / step_ms,
            );
            assert!(
                divergence.is_none(),
                "block {block} corrupt {corrupt}: speculative output diverged from greedy at {divergence:?}"
            );
        }
    }
}

/// Verification against decode steps on the oracle's prompt and continuation:
/// the same 16 positions run once as decode steps (the row-stream GEMV) and once
/// as one verification (tensor cores), with each small-row kernel. Reports the
/// largest logit and top-5 log-probability gaps per kernel and requires the same
/// greedy token at every row. The int8 kernel's v2 (`imma2`, switched on the
/// loaded model like the others) must reproduce the int8 kernel's verification
/// logits bit for bit: this is its whole-model check, through fused groups and
/// the unsplit language head.
#[test]
#[ignore = "needs the Ternary Bonsai 2 27B GGUF, a recorded llama.cpp oracle and a CUDA device"]
fn verification_logits_track_decode_steps() {
    let (Some(prompt), Ok(oracle)) = (prompt(), std::env::var("TRITIUM_BONSAI_ORACLE")) else {
        eprintln!("skipping: set TRITIUM_BONSAI_PROMPT and TRITIUM_BONSAI_ORACLE");
        return;
    };
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&oracle).expect("read oracle")).expect("oracle json");
    let continuation: Vec<u32> = oracle["tokens"]
        .as_array()
        .expect("oracle tokens")
        .iter()
        .map(|t| t.as_u64().expect("token id") as u32)
        .collect();
    let Some(mut resident) = load(prompt.len() + QWEN35_VERIFY_MAX + 1) else {
        return;
    };
    let (&last, rest) = prompt.split_last().expect("a prompt");
    let mut rows = vec![last];
    rows.extend(continuation.iter().take(QWEN35_VERIFY_MAX - 1));

    resident.reset().unwrap();
    if !rest.is_empty() {
        resident.prefill(rest).unwrap();
    }
    let steps: Vec<Vec<f32>> = rows
        .iter()
        .map(|&token| resident.step_logits(token).unwrap())
        .collect();
    let mut int8_logits: Vec<Vec<f32>> = Vec::new();
    for kernel in ["int8", "f16", "imma2"] {
        // SAFETY: run with `--test-threads=1`; read on this thread only.
        unsafe { std::env::set_var("TRITIUM_SALT_MMA_SMALL", kernel) };
        resident.reset().unwrap();
        if !rest.is_empty() {
            resident.prefill(rest).unwrap();
        }
        let greedy = resident.verify(&rows).unwrap();
        let (mut logit_gap, mut logprob_gap) = (0.0f32, 0.0f64);
        for (row, step) in steps.iter().enumerate() {
            let verified = resident.verification_logits(row).unwrap();
            match kernel {
                "int8" => int8_logits.push(verified.clone()),
                "imma2" => {
                    let int8 = &int8_logits[row];
                    let differ = verified
                        .iter()
                        .zip(int8)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(
                        differ, 0,
                        "imma2: verification row {row} differs from int8 in {differ} logits \
                         (v2 must be bit-identical to v1)"
                    );
                }
                _ => {}
            }
            assert_eq!(
                greedy[row],
                argmax(step),
                "{kernel}: verification row {row} picks a different greedy token"
            );
            for (a, b) in step.iter().zip(&verified) {
                logit_gap = logit_gap.max((a - b).abs());
            }
            let mut top: Vec<usize> = (0..step.len()).collect();
            top.select_nth_unstable_by(5, |&a, &b| step[b].total_cmp(&step[a]));
            for &id in &top[..5] {
                logprob_gap = logprob_gap
                    .max((log_softmax_at(step, id) - log_softmax_at(&verified, id)).abs());
            }
        }
        println!(
            "{kernel}: verification vs decode over {} rows: max |logit gap| {logit_gap:.4}, \
             max top-5 log-prob gap {logprob_gap:.5} nats",
            rows.len()
        );
        assert!(
            logprob_gap < 0.05,
            "{kernel}: top-5 log-probabilities drift {logprob_gap:.4} nats from decode"
        );
        resident.commit(1).unwrap();
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("TRITIUM_SALT_MMA_SMALL") };
}

/// A DFlash drafter conditioned on Bonsai's hidden states: speculative output
/// must equal greedy decode, and the run reports how many drafted tokens are
/// accepted (tau), plain and speculative throughput, and the draft and
/// verify cost per cycle. Either `z-lab/Qwen3.8-27B-DFlash2` (trained on
/// Bonsai's base model, Qwen3.8-27B) or the Qwen3.6 DFlash v1 drafter.
///
/// `TRITIUM_DFLASH_DIR` is the drafter directory; `TRITIUM_DFLASH_TOKENS`
/// (default 256) and `TRITIUM_DFLASH_BLOCK` (default: the drafter's) as in
/// `qwen36_dflash`.
#[test]
#[ignore = "needs the Ternary Bonsai 2 27B GGUF, a DFlash drafter and a CUDA device"]
fn dflash_speculative_decode_matches_greedy() {
    let Ok(drafter) = std::env::var("TRITIUM_DFLASH_DIR") else {
        eprintln!("skipping: set TRITIUM_DFLASH_DIR");
        return;
    };
    // The same chat-formatted prompt the Qwen3.6 DFlash test uses.
    const CHAT: [u32; 26] = [
        248045, 846, 198, 7734, 264, 2716, 13901, 24228, 1204, 264, 41163, 3992, 1558, 26023, 1414,
        799, 3817, 506, 264, 854, 13, 248046, 198, 248045, 74455, 198,
    ];
    let tokens: usize = std::env::var("TRITIUM_DFLASH_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(256);
    let block: Option<usize> = std::env::var("TRITIUM_DFLASH_BLOCK")
        .ok()
        .and_then(|value| value.parse().ok());
    let Some(mut resident) = load(CHAT.len() + tokens + 2 * QWEN35_VERIFY_MAX) else {
        return;
    };
    attach_dflash_drafter(&mut resident, &PathBuf::from(drafter), block).expect("attach drafter");

    resident.reset().unwrap();
    let mut reference = vec![resident.prefill(&CHAT).unwrap()];
    let started = Instant::now();
    while reference.len() < tokens {
        let next = resident.step(*reference.last().unwrap()).unwrap();
        reference.push(next);
    }
    let plain = started.elapsed().as_secs_f64() * 1000.0;

    resident.reset().unwrap();
    let mut produced = vec![resident.prefill(&CHAT).unwrap()];
    let (mut cycles, mut draft_ms, mut verify_ms) = (0usize, 0.0f64, 0.0f64);
    let mut commit_ms = 0.0f64;
    let mut histogram: Vec<usize> = Vec::new();
    let started = Instant::now();
    while produced.len() < tokens {
        let anchor = *produced.last().unwrap();
        let clock = Instant::now();
        let drafts = resident.draft(anchor).unwrap();
        draft_ms += clock.elapsed().as_secs_f64() * 1000.0;
        let mut rows = vec![anchor];
        rows.extend_from_slice(&drafts);
        let clock = Instant::now();
        let greedy = resident.verify(&rows).unwrap();
        let mut accepted = 0;
        while accepted + 1 < rows.len() && rows[accepted + 1] == greedy[accepted] {
            accepted += 1;
        }
        verify_ms += clock.elapsed().as_secs_f64() * 1000.0;
        let clock = Instant::now();
        resident.commit(accepted + 1).unwrap();
        commit_ms += clock.elapsed().as_secs_f64() * 1000.0;
        produced.extend_from_slice(&greedy[..=accepted]);
        if histogram.len() <= accepted {
            histogram.resize(accepted + 1, 0);
        }
        histogram[accepted] += 1;
        cycles += 1;
    }
    println!("cycles by drafted tokens accepted (0..): {histogram:?}");
    let spec = started.elapsed().as_secs_f64() * 1000.0;
    produced.truncate(tokens);
    let generated = (tokens - 1) as f64;
    let divergence = produced.iter().zip(&reference).position(|(a, b)| a != b);
    println!(
        "tau {:.2}  plain {:.2} ms/tok ({:.1} tok/s)  spec {:.2} ms/tok ({:.1} tok/s, {:.2}x)  \
         draft {:.2} ms  verify {:.2} ms  commit {:.2} ms per cycle",
        generated / cycles as f64,
        plain / generated,
        1000.0 * generated / plain,
        spec / generated,
        1000.0 * generated / spec,
        plain / spec,
        draft_ms / cycles as f64,
        verify_ms / cycles as f64,
        commit_ms / cycles as f64,
    );
    assert!(
        divergence.is_none(),
        "speculative output diverged from greedy at {divergence:?}"
    );
}
