//! CPU-only timing for the PLE gather used by Qwen4 serial decoding.
//! Run with `cargo run --release -p tritium-nn --example qwen4_ple_replay -- CHECKPOINT TRACE.jsonl`.
//! Each trace line has prompt_ids and output_ids (including any stop ID).
//! A final decision is never fed. Every request starts with empty context.
//! This times only table gathers. Token hashing, output hashing, parsing and
//! the rest of inference are excluded.

use serde::Deserialize;
use serde_json::json;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;
use tritium_nn::{Qwen4PleEmbeddingTable, Qwen4PleNgramHasher, Qwen4TernaryCheckpoint};

#[derive(Deserialize)]
struct Request {
    prompt_ids: Vec<u32>,
    output_ids: Vec<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let [checkpoint, trace]: [PathBuf; 2] = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "expected CHECKPOINT TRACE.jsonl")?;
    let model = Qwen4TernaryCheckpoint::open(&checkpoint, None)?;
    let text = model.text();
    let table = model.ple_table(1, 0)?;
    let hasher = Qwen4PleNgramHasher::new(
        text.ple.as_ref().ok_or("checkpoint has no PLE")?,
        text.vocab_size,
        0,
    )?;
    let context = vec![hasher.eos_token_id(); hasher.context_len()];
    let heads = hasher.ngram_heads();
    let mut requests = Vec::new();
    for line in BufReader::new(File::open(trace)?).lines() {
        let Request {
            mut prompt_ids,
            mut output_ids,
        } = serde_json::from_str(&line?)?;
        let prefill = prompt_ids.len();
        if prefill == 0 || output_ids.pop().is_none() {
            return Err("empty prompt or completion".into());
        }
        prompt_ids.append(&mut output_ids);
        let tokens: Vec<_> = prompt_ids.into_iter().map(i64::from).collect();
        let mut rows = vec![0; heads * tokens.len()];
        hasher.hash_tokens(&context, &tokens, &mut rows)?;
        requests.push((prefill * heads, rows));
    }
    if requests.is_empty() {
        return Err("empty trace".into());
    }

    let mut baseline = None;
    let mut buffer = Vec::new();
    for pass in 0..6 {
        let mut digest = blake3::Hasher::new();
        let mut times = Vec::new();
        let mut prefill_ns = 0;
        let mut decode_ns = 0;
        let mut rows = 0;
        for (prefill, ids) in &requests {
            let (prompt, decode) = ids.split_at(*prefill);
            rows += ids.len();
            for (prefilling, group, size) in [(true, prompt, 256 * heads), (false, decode, heads)] {
                for chunk in group.chunks(size) {
                    buffer.resize(chunk.len() * table.row_dim(), 0.);
                    let start = Instant::now();
                    table.gather_rows(chunk, &mut buffer)?;
                    let ns = start.elapsed().as_nanos();
                    if prefilling {
                        prefill_ns += ns;
                    } else {
                        decode_ns += ns;
                        times.push(ns);
                    }
                    for sample in &buffer {
                        digest.update(&sample.to_le_bytes());
                    }
                }
            }
        }
        let hash = digest.finalize();
        if *baseline.get_or_insert(hash) != hash {
            return Err("PLE gather changed on replay".into());
        }
        times.sort_unstable();
        println!(
            "{}",
            json!({
                "pass":pass, "requests":requests.len(), "rows":rows,
                "decode_calls":times.len(), "blake3":hash.to_hex().as_str(),
                "prefill_ns":prefill_ns, "decode_ns":decode_ns,
                "median_ns":times.get(times.len()/2),
                "p95_ns":times.get(times.len()*95/100),
            })
        );
    }
    Ok(())
}
