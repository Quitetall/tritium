//! Internal CPU diagnostic: compare the shared streaming decoder to full
//! prefix decoding on a recorded native Qwen4 serial leg. No generated text
//! leaves this process.
use std::{
    io::{self, BufRead},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};
use tritium_nn::{HfJsonTokenizer, Tokenizer};
use tritium_serve::TextDecoder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("tokenizer-compat directory")?,
    );
    let tok = Arc::new(HfJsonTokenizer::from_chat_files(&dir, 248320)?);
    let mut full = 0.;
    let mut stream = 0.;
    let mut seen = 0;
    let mut tokens = 0;
    for line in io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line?)?;
        if row["stage"] != "bench" || row["block"] != 0 || row["leg"] != 0 {
            continue;
        }
        let mut ids: Vec<u32> = serde_json::from_value(row["tokens"].clone())?;
        if let Some(id) = ids.last_mut()
            && matches!(*id, 248044 | 248046)
        {
            *id = tok.eos();
        }
        let mut previous = String::new();
        let mut expected = Vec::new();
        let mut prefix = Vec::new();
        let start = Instant::now();
        for (i, &id) in ids.iter().enumerate() {
            if id != tok.eos() {
                prefix.push(id);
            }
            let text = tok.decode(&prefix)?;
            let stable = if i + 1 == ids.len() {
                &text
            } else {
                text.trim_end_matches(char::REPLACEMENT_CHARACTER)
            };
            expected.push(
                stable
                    .strip_prefix(&previous)
                    .ok_or("revised prefix")?
                    .to_string(),
            );
            previous = stable.to_owned();
        }
        full += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut decoder = TextDecoder::new(tok.clone());
        for (i, &id) in ids.iter().enumerate() {
            let delta = decoder.push(id, i + 1 == ids.len())?;
            if delta != expected[i] {
                return Err(format!("delta mismatch at request {seen}, step {i}").into());
            }
        }
        stream += start.elapsed().as_secs_f64();
        tokens += ids.len();
        seen += 1;
    }
    if seen != 34 {
        return Err("expected all 34 requests".into());
    }
    println!(
        "{}",
        serde_json::json!({"requests":seen,"steps":tokens,"full_seconds":full,"stream_seconds":stream})
    );
    Ok(())
}
