//! Internal, non-serving control for plan 0061. Write exact greedy target
//! decisions and the final pre-mixer HC residual for shifted MTP replay.
//! qwen4_mtp_trace CHECKPOINT OUT [ALTERNATE_PLE_CHECKPOINT] < requests.jsonl
#[cfg(not(all(feature = "cuda", feature = "tokenizer")))]
fn main() {
    eprintln!("qwen4_mtp_trace requires --features cuda,tokenizer");
    std::process::exit(2);
}

#[cfg(all(feature = "cuda", feature = "tokenizer"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::{Value, json};
    use std::{
        fs::File,
        io::{self, BufRead, BufWriter, Write},
        path::PathBuf,
    };
    use tritium_nn::{
        ChatRenderOptions, HfJsonTokenizer, Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint,
        Qwen4TernaryResident, Tokenizer,
    };
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if !(2..=3).contains(&args.len()) {
        return Err("expected CHECKPOINT OUT [ALTERNATE_PLE_CHECKPOINT]".into());
    }
    let ck = Qwen4TernaryCheckpoint::open(&args[0], None)?;
    let tok = HfJsonTokenizer::from_chat_files(&ck.source().join("tokenizer-compat"), 248320)?;
    if ck.text().num_hidden_layers != 40 || ck.text().vocab_size != 248320 {
        return Err("unexpected model".into());
    }
    let cuda = tritium_cuda::CudaBackend::new(0)?;
    let opts = Qwen4ResidentLoadOptions {
        max_context: 2048,
        capture_layers: true,
        layers: None,
    };
    let mut target = Qwen4TernaryResident::load(&ck, &cuda, None, &opts)?;
    let alternate = args
        .get(2)
        .map(|p| Qwen4TernaryCheckpoint::open(p, None))
        .transpose()?;
    let mut out = BufWriter::new(File::create_new(&args[1])?);
    let mut total = 0;
    for line in io::stdin().lock().lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let messages = row["messages"]
            .as_array()
            .ok_or("missing messages")?
            .iter()
            .map(|m| {
                Ok((
                    m["role"].as_str().ok_or("role")?,
                    m["content"].as_str().ok_or("content")?,
                ))
            })
            .collect::<Result<Vec<_>, &str>>()?;
        let rendered = tok
            .render_chat_prompt_with_options(
                &messages,
                ChatRenderOptions::default().with_thinking(false),
                1 << 20,
            )?
            .ok_or("missing template")?;
        let prompt = tok.encode(&rendered)?;
        let limit = usize::try_from(row["max_new_tokens"].as_u64().ok_or("limit")?)?;
        if prompt.is_empty() || limit == 0 || prompt.len().saturating_add(limit) > 2048 {
            return Err("invalid budget".into());
        }
        target.reset()?;
        if alternate.is_some() {
            target.set_ple_table(Box::new(ck.ple_table(1, 0)?))?;
        }
        let mut ids = prompt.clone();
        let mut hashes = Vec::new();
        let mut hidden_hashes = Vec::new();
        let mut stop = false;
        for pos in 0..prompt.len() + limit - 1 {
            let logits = target.step_logits(ids[pos])?;
            if logits.len() != 248320 || !logits.iter().all(|x| x.is_finite()) {
                return Err("invalid logits".into());
            }
            let token = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .ok_or("empty logits")?
                .0 as u32;
            hashes.push(hash(&logits));
            let states = target.executor().captured_layers()?;
            if states.len() != 40 * 8192 {
                return Err("unexpected HC capture width".into());
            }
            let h = &states[39 * 8192..];
            hidden_hashes.push(hash(h));
            for x in h {
                out.write_all(&x.to_le_bytes())?;
            }
            if pos + 1 >= prompt.len() {
                ids.push(token);
                stop = matches!(token, 248044 | 248046);
                if stop {
                    break;
                }
            }
        }
        if let Some(other) = &alternate {
            target.reset()?;
            target.set_ple_table(Box::new(other.ple_table(1, 0)?))?;
            for (pos, expected) in hashes.iter().enumerate() {
                let logits = target.step_logits(ids[pos])?;
                let states = target.executor().captured_layers()?;
                if &hash(&logits) != expected || hash(&states[39 * 8192..]) != hidden_hashes[pos] {
                    return Err(format!("target divergence at position {pos}").into());
                }
            }
        }
        out.flush()?;
        println!(
            "{}",
            json!({"id":row["id"],"prompt":prompt.len(),"tokens":ids,"stop":stop,"rows":hashes.len(),"offset":total,"logits":hashes,"hc":hidden_hashes,"alternate_checked":alternate.is_some()})
        );
        total += ids.len() - 1;
    }
    if total == 0 {
        return Err("no requests".into());
    }
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "tokenizer"))]
fn hash(values: &[f32]) -> String {
    let mut h = blake3::Hasher::new();
    for chunk in values.chunks(1024) {
        let mut bytes = [0; 4096];
        for (x, buf) in chunk.iter().zip(bytes.as_chunks_mut::<4>().0) {
            buf.copy_from_slice(&x.to_le_bytes());
        }
        h.update(&bytes[..4 * chunk.len()]);
    }
    h.finalize().to_string()
}
