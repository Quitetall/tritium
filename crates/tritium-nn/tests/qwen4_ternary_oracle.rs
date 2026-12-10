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
//!
//! `TRITIUM_QWEN4_PLE_GGUF` (the Q8_0 GGUF's splits, `:`-separated) adds a
//! second pass with the GGUF's IQ4_NL PLE table held in memory;
//! `TRITIUM_QWEN4_PLE_INT8` (a directory written by `scripts/qwen4-ple-int8.py`)
//! adds a pass with the per-row int8 table (`TRITIUM_QWEN4_PLE_INT8_RESIDENCY`
//! = `memory`, the default, or `file`).
#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::Instant;

use serde_json::Value;
use tritium_nn::{
    Qwen4PleEmbeddingTable, Qwen4PleInt8Residency, Qwen4PleInt8Table, Qwen4ResidentLoadOptions,
    Qwen4TernaryCheckpoint, Qwen4TernaryResident, qwen4_gguf_ple_table_in_memory,
};

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn int8_residency() -> Qwen4PleInt8Residency {
    match std::env::var("TRITIUM_QWEN4_PLE_INT8_RESIDENCY").as_deref() {
        Ok("file") => Qwen4PleInt8Residency::File,
        _ => Qwen4PleInt8Residency::InMemory,
    }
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
    let mut corrected = 0;
    for (name, want) in checksums {
        let Some(rest) = name.strip_prefix("model.language_model.layers.") else {
            continue;
        };
        let (layer, stem) = rest.split_once('.').expect("layer index");
        let layer: usize = layer.parse().expect("layer");
        // Expert extra planes are checked folded into their stack.
        if (layer != 12 && layer != 15) || stem.ends_with(".extra_plane") {
            continue;
        }
        let shape: Vec<usize> = floats(&want["shape"]).iter().map(|&d| d as usize).collect();
        let cols = *shape.last().expect("cols");
        let rows = shape[..shape.len() - 1].iter().product();
        // Ternary planes or, under the `q8_0-linears` extension, Q8_0; under
        // `expert-extra-planes`, an expert stack with its extra planes.
        let values = checkpoint
            .dequantize_linear(layer, stem, rows, cols)
            .expect("dequantize");
        assert_checksum(name, &values, want);
        // The `lowrank-correction` extension: the oracle checksums `W_hat` above and
        // the bf16 factors separately (the folded `W_hat + U V` depends on the
        // matmul's summation order), so both sides must agree on which tensors carry
        // a correction.
        let correction = if shape.len() == 3 {
            checkpoint.lowrank_experts(layer, stem, shape[0], shape[1], shape[2])
        } else {
            checkpoint.lowrank(layer, stem, rows, cols)
        }
        .expect("low-rank correction");
        match (correction, want.get("lowrank")) {
            (None, None) => {}
            (Some(correction), Some(lowrank)) => {
                let widen = |bits: &[u16]| -> Vec<f32> {
                    bits.iter()
                        .map(|&b| half::bf16::from_bits(b).to_f32())
                        .collect()
                };
                assert_eq!(
                    Some(correction.rank as u64),
                    lowrank["rank"].as_u64(),
                    "{name}: rank"
                );
                assert_checksum(&format!("{name} U"), &widen(&correction.u), &lowrank["u"]);
                assert_checksum(&format!("{name} V"), &widen(&correction.v), &lowrank["v"]);
                corrected += 1;
            }
            (ours, _) => panic!(
                "{name}: the checkpoint {} a low-rank correction but the oracle {} (an oracle \
                 written before the factor checksums?)",
                if ours.is_some() { "has" } else { "has no" },
                if ours.is_some() {
                    "records none"
                } else {
                    "records one"
                },
            ),
        }
        checked += 1;
    }
    eprintln!(
        "dequantization checksums: {checked} tensors match, {corrected} with low-rank factors \
         (layers 12 and 15)"
    );
    assert!(checked >= 15, "too few tensors checked: {checked}");
}

/// `values` against one oracle checksum: the first 8 exactly, the sums to 1e-9
/// relative.
fn assert_checksum(name: &str, values: &[f32], want: &Value) {
    let sum: f64 = values.iter().map(|&v| f64::from(v)).sum();
    let squares: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let first8: Vec<f64> = values[..8.min(values.len())]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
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
}

/// Gate (b) over every oracle prompt: teacher-forced top-20 log-probability
/// gaps and top-1 agreement, then free-running greedy agreement. Returns the
/// free-running `(agreeing prefix, length)` per prompt.
fn oracle_agreement(
    model: &mut Qwen4TernaryResident,
    oracle: &Value,
    label: &str,
) -> Vec<(usize, usize)> {
    let mut worst_gap = 0.0f64;
    let mut positions = 0usize;
    let mut top1_agree = 0usize;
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
        // (oracle top-20 ids, logprobs) per position: the prompt, then steps 1..
        // (each after appending generated[k - 1]).
        let mut targets: Vec<(u32, Vec<u32>, Vec<f64>)> = prompt
            .iter()
            .enumerate()
            .map(|(position, &token)| {
                (
                    token,
                    ids(&prefill_ids[position]),
                    floats(&prefill_logprobs[position]),
                )
            })
            .collect();
        for (step, value) in result["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .enumerate()
            .skip(1)
        {
            targets.push((
                generated[step - 1],
                ids(&value["top"]["ids"][0]),
                floats(&value["top"]["logprobs"][0]),
            ));
        }
        let mut gaps = Vec::new();
        let mut first_disagreement = None;
        for (position, (token, top_ids, top_logprobs)) in targets.iter().enumerate() {
            let logits = model.step_logits(*token).expect("step");
            gaps.push(top_gap(&log_softmax(&logits), top_ids, top_logprobs));
            if argmax_first(&logits) == top_ids[0] {
                top1_agree += 1;
            } else if first_disagreement.is_none() {
                first_disagreement = Some(position);
            }
        }
        positions += gaps.len();
        let max_gap = gaps.iter().copied().fold(0.0, f64::max);
        let mean_gap = gaps.iter().sum::<f64>() / gaps.len() as f64;
        worst_gap = worst_gap.max(max_gap);
        let ours = model.generate(&prompt, generated.len()).expect("generate");
        let agree = ours
            .iter()
            .zip(&generated)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "[{label}] prompt {index}: top-20 logprob gap max {max_gap:.3e} mean {mean_gap:.3e}; \
             teacher-forced top-1 first disagreement at position {:?} (prompt has {}); \
             free-running greedy prefix {agree}/{}",
            first_disagreement,
            prompt.len(),
            generated.len()
        );
        if agree < generated.len() {
            eprintln!("[{label}]   ours   {ours:?}\n[{label}]   oracle {generated:?}");
        }
        greedy_report.push((agree, generated.len()));
    }
    eprintln!(
        "[{label}] gate (b): worst top-20 logprob gap {worst_gap:.3e} over {positions} positions; \
         teacher-forced top-1 agreement {top1_agree}/{positions}"
    );
    greedy_report
}

/// Gate (c): prefill and decode rates from `prompt`, run twice (the second run
/// finds the PLE rows it reads in the page cache), then the per-phase device
/// breakdown of one step.
fn rates(model: &mut Qwen4TernaryResident, prompt: &[u32], label: &str) {
    let decode_tokens = 128;
    model.generate(prompt, 4).expect("warm-up");
    for pass in ["first", "second"] {
        model.reset().expect("reset");
        let started = Instant::now();
        let mut next = model.prefill(prompt).expect("prefill");
        let prefill_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        for _ in 0..decode_tokens {
            next = model.step(next).expect("step");
        }
        let decode_seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "[{label}] gate (c) {pass} pass: prefill {} tokens {:.1} tok/s (token by token); \
             decode {decode_tokens} tokens {:.1} tok/s ({:.3} ms/token)",
            prompt.len(),
            prompt.len() as f64 / prefill_seconds,
            decode_tokens as f64 / decode_seconds,
            decode_seconds * 1e3 / decode_tokens as f64,
        );
    }
    device_decode_rate(model, prompt, label);
    prefill_rates(model, label);
    model.reset().expect("reset");
    model.prefill(prompt).expect("prefill");
    let (phases, total) = model.profile_step(prompt[0]).expect("profile");
    eprintln!("[{label}] one step, eager launches event-timed: {total:.3} ms");
    for (phase, ms, launches) in &phases {
        eprintln!("[{label}]   {phase:?}: {ms:.3} ms over {launches} launches");
    }
    eprintln!(
        "[{label}] launches per step: {}",
        model.executor().launches_per_step()
    );
}

/// A deterministic prompt of `len` tokens: the oracle's prompts and generations,
/// cycled.
fn long_prompt(oracle: &Value, len: usize) -> Vec<u32> {
    let mut pool = Vec::new();
    for result in oracle["results"].as_array().expect("results") {
        pool.extend(ids(&result["prompt_ids"]));
        pool.extend(ids(&result["generated_ids"]));
    }
    pool.iter().copied().cycle().take(len).collect()
}

/// Prefill rate at several prompt lengths, batched and token by token, timed on
/// the device side: the embedding and PLE rows are gathered first (timed apart;
/// the bf16 PLE table is read from disk), then fed. Each rate includes the last
/// token's full decode step and is a second, warm pass.
fn prefill_rates(model: &mut Qwen4TernaryResident, label: &str) {
    let oracle = oracle().expect("oracle");
    let hidden = 2048;
    for len in [16usize, 128, 512, 2048] {
        let prompt = long_prompt(&oracle, len);
        let mut batched = 0.0;
        let mut single = 0.0;
        let mut gather = 0.0;
        for _ in 0..2 {
            model.reset().expect("reset");
            let started = Instant::now();
            let (embeddings, ple) = model.gather_rows(&prompt).expect("gather");
            gather = started.elapsed().as_secs_f64();
            let ple_dim = ple.len() / len;
            let ple_rows = |range: std::ops::Range<usize>| {
                (ple_dim != 0).then(|| &ple[range.start * ple_dim..range.end * ple_dim])
            };
            let executor = model.executor_mut();
            executor.reset().expect("reset");
            let started = Instant::now();
            executor
                .feed_rows(&embeddings[..(len - 1) * hidden], ple_rows(0..len - 1))
                .expect("batched prefill");
            let a = executor
                .step(&embeddings[(len - 1) * hidden..], ple_rows(len - 1..len))
                .expect("step");
            batched = started.elapsed().as_secs_f64();
            executor.reset().expect("reset");
            let started = Instant::now();
            for t in 0..len - 1 {
                executor
                    .feed(
                        &embeddings[t * hidden..(t + 1) * hidden],
                        ple_rows(t..t + 1),
                    )
                    .expect("feed");
            }
            let b = executor
                .step(&embeddings[(len - 1) * hidden..], ple_rows(len - 1..len))
                .expect("step");
            single = started.elapsed().as_secs_f64();
            assert_eq!(
                a, b,
                "batched and token-by-token prefill disagree at {len} tokens"
            );
        }
        eprintln!(
            "[{label}] prefill {len} tokens (device side): batched {:.1} tok/s ({:.1} ms), token \
             by token {:.1} tok/s ({:.1} ms); host row gather {:.1} ms",
            len as f64 / batched,
            batched * 1e3,
            len as f64 / single,
            single * 1e3,
            gather * 1e3
        );
    }
    let chunk = tritium_cuda::QWEN4_PREFILL_CHUNK;
    let prompt = long_prompt(&oracle, chunk);
    model.reset().expect("reset");
    let (phases, total) = model.profile_prefill(&prompt).expect("profile prefill");
    eprintln!(
        "[{label}] one {chunk}-token prefill chunk, eager launches event-timed: {total:.3} ms \
         ({:.1} us/token)",
        total * 1e3 / chunk as f64
    );
    for (phase, ms, launches) in &phases {
        eprintln!("[{label}]   {phase:?}: {ms:.3} ms over {launches} launches");
    }
    model.reset().expect("reset");
}

/// Warm decode on the device side, graphs on: one token's rows gathered once and
/// stepped `count` times (positions advance; the host gather is out of the loop).
fn device_decode_rate(model: &mut Qwen4TernaryResident, prompt: &[u32], label: &str) {
    let count = 256;
    model.reset().expect("reset");
    model.prefill(prompt).expect("prefill");
    let (embedding, ple) = model.gather_rows(&prompt[..1]).expect("gather");
    let ple = (!ple.is_empty()).then_some(ple.as_slice());
    let executor = model.executor_mut();
    for _ in 0..8 {
        executor.step(&embedding, ple).expect("warm-up");
    }
    let started = Instant::now();
    for _ in 0..count {
        executor.step(&embedding, ple).expect("step");
    }
    let seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "[{label}] warm decode, device side, graphs on: {count} tokens {:.1} tok/s ({:.3} \
         ms/token)",
        count as f64 / seconds,
        seconds * 1e3 / count as f64
    );
    model.reset().expect("reset");
}

/// Batched prefill against token-by-token feeding on every oracle prompt: the
/// logits after the prompt (bitwise, else the max relative difference) and the
/// greedy continuation.
fn batched_prefill_parity(model: &mut Qwen4TernaryResident, oracle: &Value, label: &str) {
    let mut identical = 0usize;
    let mut worst = 0.0f64;
    let mut prompts = 0usize;
    for result in oracle["results"].as_array().expect("results") {
        let prompt = ids(&result["prompt_ids"]);
        let generated = ids(&result["generated_ids"]);
        model.reset().expect("reset");
        let batched = model.prefill_logits(&prompt).expect("batched prefill");
        let batched_greedy = model.generate(&prompt, generated.len()).expect("generate");
        model.reset().expect("reset");
        for &token in &prompt[..prompt.len() - 1] {
            model.feed(token).expect("feed");
        }
        let single = model.step_logits(prompt[prompt.len() - 1]).expect("step");
        let mut next = argmax_first(&single);
        let mut single_greedy = vec![next];
        while single_greedy.len() < generated.len() {
            next = model.step(next).expect("step");
            single_greedy.push(next);
        }
        let peak = single.iter().fold(0.0f32, |p, v| p.max(v.abs()));
        let diff = batched
            .iter()
            .zip(&single)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        worst = worst.max(f64::from(diff / peak.max(f32::MIN_POSITIVE)));
        identical += usize::from(batched == single);
        prompts += 1;
        assert_eq!(
            argmax_first(&batched),
            argmax_first(&single),
            "[{label}] batched prefill changes the next token"
        );
        assert_eq!(
            batched_greedy, single_greedy,
            "[{label}] batched prefill changes the greedy continuation"
        );
    }
    eprintln!(
        "[{label}] batched vs token-by-token prefill: logits bit-identical on {identical}/{prompts} \
         prompts, max |diff| / max |logit| {worst:.3e}; greedy continuations identical"
    );
}

#[test]
#[ignore = "needs the Qwen4 ternary checkpoint, the oracle and a CUDA device with ~17 GB free"]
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

    let exact = oracle_agreement(&mut model, &oracle, "bf16 PLE table");
    batched_prefill_parity(&mut model, &oracle, "bf16 PLE table");
    let prompt = ids(&oracle["results"][0]["prompt_ids"]);
    rates(&mut model, &prompt, "bf16 PLE table");

    // Optional: the GGUF's IQ4_NL table held in memory (lossy; for speed).
    if let Some(splits) = std::env::var_os("TRITIUM_QWEN4_PLE_GGUF") {
        let splits: Vec<PathBuf> = std::env::split_paths(&splits).collect();
        let config =
            std::fs::read_to_string(checkpoint.source().join("config.json")).expect("config");
        let started = Instant::now();
        let table = qwen4_gguf_ple_table_in_memory(&splits, &config).expect("IQ4_NL table");
        eprintln!(
            "IQ4_NL PLE table read in {:.1} s",
            started.elapsed().as_secs_f64()
        );
        model.set_ple_table(table).expect("swap table");
        oracle_agreement(&mut model, &oracle, "IQ4_NL PLE table in RAM");
        rates(&mut model, &prompt, "IQ4_NL PLE table in RAM");
    }

    // Optional: the per-row int8 table (`scripts/qwen4-ple-int8.py`).
    if let Some(dir) = env_path("TRITIUM_QWEN4_PLE_INT8") {
        let residency = int8_residency();
        let started = Instant::now();
        let table = Qwen4PleInt8Table::open(&dir, residency).expect("int8 table");
        eprintln!(
            "int8 PLE table ({residency:?}) opened in {:.1} s",
            started.elapsed().as_secs_f64()
        );
        model.set_ple_table(Box::new(table)).expect("swap table");
        let label = format!("int8 PLE table ({residency:?})");
        oracle_agreement(&mut model, &oracle, &label);
        batched_prefill_parity(&mut model, &oracle, &label);
        rates(&mut model, &prompt, &label);
    }

    for (agree, total) in exact {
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

/// Rows compared by the PLE table diagnostics: shard edges and a spread sample.
fn diagnostic_rows(rows: u64) -> Vec<u64> {
    [0u64, 1, 2, 1_250_027, 1_250_028, 40_000_001, 80_000_000]
        .into_iter()
        .chain((0..4096).map(|i| (i * 39_063 + 977) % rows))
        .collect()
}

/// Relative L2 and cosine of `other` against `exact` on `rows`; returns the
/// worst relative L2.
fn compare_tables(
    label: &str,
    exact: &dyn Qwen4PleEmbeddingTable,
    other: &dyn Qwen4PleEmbeddingTable,
    rows: &[u64],
) -> f64 {
    let dim = exact.row_dim();
    assert_eq!(other.row_dim(), dim);
    assert_eq!(other.rows(), exact.rows());
    let mut a = vec![0.0f32; rows.len() * dim];
    let mut b = vec![0.0f32; rows.len() * dim];
    exact.gather_rows(rows, &mut a).expect("bf16 rows");
    other.gather_rows(rows, &mut b).expect("rows");
    let (mut worst, mut sum, mut worst_cos) = (0.0f64, 0.0f64, 1.0f64);
    let (mut err2, mut ref2) = (0.0f64, 0.0f64);
    for (index, (x, y)) in a.chunks(dim).zip(b.chunks(dim)).enumerate() {
        let dot: f64 = x
            .iter()
            .zip(y)
            .map(|(p, q)| f64::from(*p) * f64::from(*q))
            .sum();
        let nx2: f64 = x.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>();
        let ny: f64 = y.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
        let d2: f64 = x
            .iter()
            .zip(y)
            .map(|(p, q)| f64::from(p - q).powi(2))
            .sum::<f64>();
        let nx = nx2.sqrt();
        let rel = d2.sqrt() / nx.max(1e-30);
        let cos = dot / (nx * ny).max(1e-30);
        worst = worst.max(rel);
        worst_cos = worst_cos.min(cos);
        sum += rel;
        err2 += d2;
        ref2 += nx2;
        if index < 8 || rel > 0.2 {
            eprintln!(
                "[{label}] row {}: |bf16| {nx:.4} |other| {ny:.4} cos {cos:.5} rel L2 {rel:.4}",
                rows[index]
            );
        }
    }
    eprintln!(
        "{label} vs bf16 PLE rows over {} rows: relative L2 mean {:.5} worst {worst:.5}, \
         global {:.5}, worst cosine {worst_cos:.6}",
        rows.len(),
        sum / rows.len() as f64,
        (err2 / ref2).sqrt()
    );
    worst
}

/// Diagnostic: the GGUF's IQ4_NL PLE table against the exact bf16 source
/// shards, row by row (relative L2 and cosine).
#[test]
#[ignore = "needs the Qwen4 ternary checkpoint and TRITIUM_QWEN4_PLE_GGUF"]
fn iq4_nl_ple_table_matches_the_bf16_rows() {
    let (Some(checkpoint), Some(splits)) =
        (checkpoint(), std::env::var_os("TRITIUM_QWEN4_PLE_GGUF"))
    else {
        eprintln!("skipping: TRITIUM_QWEN4_TERNARY / TRITIUM_QWEN4_PLE_GGUF not set");
        return;
    };
    let splits: Vec<PathBuf> = std::env::split_paths(&splits).collect();
    let config = std::fs::read_to_string(checkpoint.source().join("config.json")).expect("config");
    let iq4 = qwen4_gguf_ple_table_in_memory(&splits, &config).expect("IQ4_NL table");
    let exact = checkpoint.ple_table(1, 0).expect("bf16 table");
    compare_tables(
        "IQ4_NL",
        &exact,
        iq4.as_ref(),
        &diagnostic_rows(exact.rows()),
    );
}

/// Diagnostic (host only, no GPU): the per-row int8 PLE table against the exact
/// bf16 source shards. Reads the int8 rows from the file (no 20.8 GB load).
#[test]
#[ignore = "needs the Qwen4 ternary checkpoint and TRITIUM_QWEN4_PLE_INT8"]
fn int8_ple_table_matches_the_bf16_rows() {
    let (Some(checkpoint), Some(dir)) = (checkpoint(), env_path("TRITIUM_QWEN4_PLE_INT8")) else {
        eprintln!("skipping: TRITIUM_QWEN4_TERNARY / TRITIUM_QWEN4_PLE_INT8 not set");
        return;
    };
    let int8 = Qwen4PleInt8Table::open(&dir, Qwen4PleInt8Residency::File).expect("int8 table");
    let exact = checkpoint.ple_table(1, 0).expect("bf16 table");
    let worst = compare_tables("int8", &exact, &int8, &diagnostic_rows(exact.rows()));
    assert!(
        worst < 0.02,
        "int8 row error {worst} above the converter's bound"
    );
}
