//! Gates (b) and (c) of the resident Qwen4 ternary executor, on the real
//! checkpoint: dequantization checksums, top-20 log-probabilities and greedy
//! continuations against the fp32 reference oracle, then decode and prefill rates
//! with a per-phase breakdown.
//!
//! ```text
//! TRITIUM_QWEN4_TERNARY=/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq \
//! TRITIUM_QWEN4_ORACLE=/mnt/4tb/artifacts/Tritium/keep/qwen4-ptq/oracle/oracle.json \
//!   cargo test -p tritium-nn --release --features cuda --test qwen4_ternary_oracle -- \
//!   --ignored --nocapture --test-threads=1
//! ```
#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::Instant;

use serde_json::Value;
use tritium_nn::{Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint, Qwen4TernaryResident};

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn oracle() -> Option<Value> {
    let path = env_path("TRITIUM_QWEN4_ORACLE")?;
    Some(serde_json::from_slice(&std::fs::read(path).expect("oracle")).expect("oracle json"))
}

fn checkpoint() -> Option<Qwen4TernaryCheckpoint> {
    let dir = env_path("TRITIUM_QWEN4_TERNARY")?;
    Some(Qwen4TernaryCheckpoint::open(&dir, None).expect("checkpoint"))
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("id array")
        .iter()
        .map(|id| id.as_u64().expect("id") as u32)
        .collect()
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("float array")
        .iter()
        .map(|v| v.as_f64().expect("float"))
        .collect()
}

/// f64 log-softmax of fp32 logits.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
    let log_sum = sum.ln();
    logits
        .iter()
        .map(|l| f64::from(l - max) - log_sum)
        .collect()
}

/// The oracle's tie rule: first index of the maximum.
fn argmax_first(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as u32
}

/// Largest |ours - oracle| over the oracle's top-20 ids.
fn top_gap(ours: &[f64], top_ids: &[u32], top_logprobs: &[f64]) -> f64 {
    top_ids
        .iter()
        .zip(top_logprobs)
        .map(|(&id, &want)| (ours[id as usize] - want).abs())
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "needs the Qwen4 ternary checkpoint and oracle (TRITIUM_QWEN4_TERNARY, TRITIUM_QWEN4_ORACLE)"]
fn dequantization_reproduces_the_oracle_checksums() {
    let (Some(checkpoint), Some(oracle)) = (checkpoint(), oracle()) else {
        eprintln!("skipping: TRITIUM_QWEN4_TERNARY / TRITIUM_QWEN4_ORACLE not set");
        return;
    };
    let checksums = oracle["dequantized_checksums"]
        .as_object()
        .expect("checksums");
    // Every layer would read 14 GB; one DeltaNet and one attention layer cover
    // every tensor kind, and the rest is the same code.
    let mut checked = 0;
    for (name, want) in checksums {
        let Some(rest) = name.strip_prefix("model.language_model.layers.") else {
            continue;
        };
        let (layer, stem) = rest.split_once('.').expect("layer index");
        let layer: usize = layer.parse().expect("layer");
        if layer != 12 && layer != 15 {
            continue;
        }
        let shape: Vec<usize> = floats(&want["shape"]).iter().map(|&d| d as usize).collect();
        let cols = *shape.last().expect("cols");
        let rows = shape[..shape.len() - 1].iter().product();
        let values = checkpoint
            .ternary(layer, stem, rows, cols)
            .expect("ternary")
            .dequantize()
            .expect("dequantize");
        let sum: f64 = values.iter().map(|&v| f64::from(v)).sum();
        let squares: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let first8: Vec<f64> = values[..8].iter().map(|&v| f64::from(v)).collect();
        let want_sum = want["sum"].as_f64().expect("sum");
        let want_squares = want["sum_squares"].as_f64().expect("sum_squares");
        assert_eq!(first8, floats(&want["first8"]), "{name}: first8");
        assert!(
            (sum - want_sum).abs() <= 1e-9 * want_squares.max(1.0),
            "{name}: sum {sum} vs {want_sum}"
        );
        assert!(
            (squares - want_squares).abs() <= 1e-9 * want_squares.max(1.0),
            "{name}: sum of squares {squares} vs {want_squares}"
        );
        checked += 1;
    }
    eprintln!("dequantization checksums: {checked} tensors match (layers 12 and 15)");
    assert!(checked >= 15, "too few tensors checked: {checked}");
}

#[test]
#[ignore = "needs the Qwen4 ternary checkpoint, the oracle and a CUDA device with ~17 GB free"]
#[allow(clippy::too_many_lines)]
fn resident_matches_the_oracle_and_reports_rates() {
    let (Some(checkpoint), Some(oracle)) = (checkpoint(), oracle()) else {
        eprintln!("skipping: TRITIUM_QWEN4_TERNARY / TRITIUM_QWEN4_ORACLE not set");
        return;
    };
    let cuda = tritium_cuda::CudaBackend::new(0).expect("CUDA device");
    let started = Instant::now();
    let mut model = Qwen4TernaryResident::load(
        &checkpoint,
        &cuda,
        None,
        &Qwen4ResidentLoadOptions {
            max_context: 2048,
            capture_layers: false,
            layers: None,
        },
    )
    .expect("load");
    eprintln!("load: {:.1} s", started.elapsed().as_secs_f64());

    // Gate (b): teacher-forced top-20 log-probabilities over the prompt and the
    // oracle's continuation, then free-running greedy agreement.
    let mut worst_gap = 0.0f64;
    let mut gaps = Vec::new();
    let mut top1_agree = 0usize;
    let mut top1_total = 0usize;
    let mut greedy_report = Vec::new();
    for (index, result) in oracle["results"]
        .as_array()
        .expect("results")
        .iter()
        .enumerate()
    {
        let prompt = ids(&result["prompt_ids"]);
        let generated = ids(&result["generated_ids"]);
        model.reset().expect("reset");
        let prefill_ids = result["prefill"]["ids"].as_array().expect("prefill ids");
        let prefill_logprobs = result["prefill"]["logprobs"]
            .as_array()
            .expect("prefill lp");
        let mut sequence_gaps = Vec::new();
        let mut first_disagreement = None;
        for (position, &token) in prompt.iter().enumerate() {
            let logits = model.step_logits(token).expect("step");
            let ours = log_softmax(&logits);
            let top_ids = ids(&prefill_ids[position]);
            let gap = top_gap(&ours, &top_ids, &floats(&prefill_logprobs[position]));
            sequence_gaps.push(gap);
            top1_total += 1;
            if argmax_first(&logits) == top_ids[0] {
                top1_agree += 1;
            } else if first_disagreement.is_none() {
                first_disagreement = Some(format!("prompt position {position}"));
            }
        }
        // Steps 1..15 are after appending generated[k-1].
        let steps = result["steps"].as_array().expect("steps");
        for (step, value) in steps.iter().enumerate().skip(1) {
            let logits = model.step_logits(generated[step - 1]).expect("step");
            let ours = log_softmax(&logits);
            let top_ids = ids(&value["top"]["ids"][0]);
            let gap = top_gap(&ours, &top_ids, &floats(&value["top"]["logprobs"][0]));
            sequence_gaps.push(gap);
            top1_total += 1;
            if argmax_first(&logits) == top_ids[0] {
                top1_agree += 1;
            } else if first_disagreement.is_none() {
                first_disagreement = Some(format!("step {step}"));
            }
        }
        let max_gap = sequence_gaps.iter().copied().fold(0.0, f64::max);
        let mean_gap = sequence_gaps.iter().sum::<f64>() / sequence_gaps.len() as f64;
        worst_gap = worst_gap.max(max_gap);
        gaps.extend(sequence_gaps);

        // Free-running greedy from the prompt.
        let ours = model.generate(&prompt, generated.len()).expect("generate");
        let agree = ours
            .iter()
            .zip(&generated)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "prompt {index}: top-20 logprob gap max {max_gap:.3e} mean {mean_gap:.3e}; \
             teacher-forced top-1 first disagreement: {}; free-running greedy prefix \
             {agree}/{} (ours {ours:?})",
            first_disagreement.as_deref().unwrap_or("none"),
            generated.len()
        );
        greedy_report.push((agree, generated.len()));
    }
    eprintln!(
        "gate (b): worst top-20 logprob gap {worst_gap:.3e} over {} positions; teacher-forced \
         top-1 agreement {top1_agree}/{top1_total}",
        gaps.len()
    );

    // Gate (c): rates. Decode from the first prompt with graphs on, after warm-up.
    let prompt = ids(&oracle["results"][0]["prompt_ids"]);
    let decode_tokens = 128;
    model.generate(&prompt, 8).expect("warm-up");
    model.reset().expect("reset");
    let started = Instant::now();
    let mut next = model.prefill(&prompt).expect("prefill");
    let prefill_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    for _ in 0..decode_tokens {
        next = model.step(next).expect("step");
    }
    let decode_seconds = started.elapsed().as_secs_f64();
    // The same tokens again: the PLE rows are now in the page cache.
    let tokens_run = model.position();
    model.reset().expect("reset");
    let replay: Vec<u32> = {
        let mut out = model
            .generate(&prompt, decode_tokens + 1)
            .expect("generate");
        out.truncate(decode_tokens + 1);
        out
    };
    model.reset().expect("reset");
    for &token in &prompt {
        model.feed(token).expect("feed");
    }
    let started = Instant::now();
    for &token in &replay[..decode_tokens] {
        model.step(token).expect("step");
    }
    let warm_seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "gate (c): prefill {} tokens in {:.1} ms ({:.1} tok/s, token by token); decode \
         {decode_tokens} tokens {:.1} tok/s cold PLE rows, {:.1} tok/s warm ({} positions)",
        prompt.len(),
        prefill_seconds * 1e3,
        prompt.len() as f64 / prefill_seconds,
        decode_tokens as f64 / decode_seconds,
        decode_tokens as f64 / warm_seconds,
        tokens_run
    );

    // Per-phase device time for one decode step (eager, event-timed).
    let (phases, total) = model.profile_step(replay[decode_tokens]).expect("profile");
    eprintln!("per-step device breakdown (eager launches, {total:.3} ms total):");
    for (phase, ms, launches) in &phases {
        eprintln!("  {phase:?}: {ms:.3} ms over {launches} launches");
    }
    let host_gather = {
        let started = Instant::now();
        let iterations = 32;
        model.reset().expect("reset");
        for &token in &replay[..iterations] {
            model.feed(token).expect("feed");
        }
        started.elapsed().as_secs_f64() / iterations as f64
    };
    eprintln!(
        "feed (no head) incl. host gathers: {:.3} ms/token",
        host_gather * 1e3
    );
    for (agree, total) in greedy_report {
        assert!(
            agree > 0,
            "greedy continuation diverges at once ({agree}/{total})"
        );
    }
}

/// Development aid: load the first `TRITIUM_QWEN4_LAYERS` decoder layers of the
/// real checkpoint (the head still runs) and report the step time and its
/// per-phase breakdown. No oracle comparison: a truncated model has none.
#[test]
#[ignore = "needs the Qwen4 ternary checkpoint and TRITIUM_QWEN4_LAYERS"]
fn partial_model_smoke() {
    let (Some(checkpoint), Some(layers)) = (
        checkpoint(),
        std::env::var("TRITIUM_QWEN4_LAYERS")
            .ok()
            .and_then(|layers| layers.parse::<usize>().ok()),
    ) else {
        eprintln!("skipping: TRITIUM_QWEN4_TERNARY / TRITIUM_QWEN4_LAYERS not set");
        return;
    };
    let cuda = tritium_cuda::CudaBackend::new(0).expect("CUDA device");
    let started = Instant::now();
    let mut model = Qwen4TernaryResident::load(
        &checkpoint,
        &cuda,
        None,
        &Qwen4ResidentLoadOptions {
            max_context: 256,
            capture_layers: false,
            layers: Some(layers),
        },
    )
    .expect("load");
    eprintln!(
        "load {layers} layers: {:.1} s, {} launches per step",
        started.elapsed().as_secs_f64(),
        model.executor().launches_per_step()
    );
    let prompt = [760u32, 6511, 314, 9338, 369];
    let logits = {
        for &token in &prompt[..4] {
            model.feed(token).expect("feed");
        }
        model.step_logits(prompt[4]).expect("logits")
    };
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
    let generated = model.generate(&prompt, 64).expect("generate");
    let started = Instant::now();
    let again = model.generate(&prompt, 64).expect("generate");
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(generated, again, "reset does not reproduce greedy decode");
    eprintln!(
        "{layers} layers: {:.2} ms per token over {} tokens (warm PLE rows)",
        seconds * 1e3 / (prompt.len() + 64) as f64,
        prompt.len() + 64
    );
    let (phases, total) = model.profile_step(generated[63]).expect("profile");
    eprintln!("eager breakdown, {total:.3} ms:");
    for (phase, ms, launches) in &phases {
        eprintln!("  {phase:?}: {ms:.3} ms over {launches} launches");
    }
}
