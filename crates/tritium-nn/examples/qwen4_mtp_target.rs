//! Private benchmark worker, stdin JSONL commands, stdout JSON line then
//! exactly rows*8192 little-endian f32 values. Never listens on a socket.
#[cfg(not(all(feature = "cuda", feature = "tokenizer")))]
fn main() {
    eprintln!("requires cuda,tokenizer");
    std::process::exit(2);
}

#[cfg(all(feature = "cuda", feature = "tokenizer"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::{Value, json};
    use std::{
        io::{self, BufRead, Write},
        path::Path,
        time::Instant,
    };
    use tritium_nn::{
        ChatRenderOptions, HfJsonTokenizer, Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint,
        Qwen4TernaryResident, Tokenizer,
    };
    let started = Instant::now();
    let path = std::env::args_os().nth(1).ok_or("expected CHECKPOINT")?;
    let ck = Qwen4TernaryCheckpoint::open(Path::new(&path), None)?;
    if ck.text().num_hidden_layers != 40
        || ck.text().vocab_size != 248320
        || ck.text().hidden_size != 2048
    {
        return Err("wrong verification profile".into());
    }
    let tok = HfJsonTokenizer::from_chat_files(&ck.source().join("tokenizer-compat"), 248320)?;
    let cuda = tritium_cuda::CudaBackend::new(0)?;
    let mut target = Qwen4TernaryResident::load(
        &ck,
        &cuda,
        None,
        &Qwen4ResidentLoadOptions {
            max_context: 2048,
            capture_layers: false,
            layers: None,
        },
    )?;
    println!("{}", json!({"load":started.elapsed().as_secs_f64()}));
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let cmd: Value = serde_json::from_str(&line?)?;
        let now = Instant::now();
        let mut prompt = vec![];
        let mut states = Vec::new();
        let mut tokens = Vec::new();
        let mut finish = "";
        let mut intervals = vec![];
        match cmd["op"].as_str() {
            Some("start" | "serial") => {
                target.reset()?;
                let messages = cmd["messages"]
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
                prompt = tok.encode(&rendered)?;
                let cap = usize::try_from(cmd["max_new_tokens"].as_u64().ok_or("budget")?)?;
                if prompt.is_empty() || cap == 0 || prompt.len().saturating_add(cap) > 2048 {
                    return Err("invalid context".into());
                }
                if cmd["op"] == "serial" {
                    let mut next = target.prefill(&prompt)?;
                    for i in 1..=cap {
                        intervals.push(now.elapsed().as_secs_f64());
                        tokens.push(next);
                        if matches!(next, 248044 | 248046) {
                            finish = "stop";
                            break;
                        }
                        if i == cap {
                            finish = "length";
                            break;
                        }
                        next = target.step(next)?;
                    }
                } else {
                    let (&last, body) = prompt.split_last().unwrap();
                    for chunk in body.chunks(256) {
                        let (embeddings, ple) = target.gather_rows(chunk)?;
                        states.extend(target.executor_mut().feed_hc(&embeddings, &ple)?);
                    }
                    let (ids, h) = target.verify_chain(&[last], false)?;
                    states.extend(h);
                    tokens = ids;
                }
            }
            Some("verify" | "forced" | "serial_step") => {
                let ids: Vec<u32> = serde_json::from_value(cmd["tokens"].clone())?;
                if !(1..=4).contains(&ids.len()) {
                    return Err("expected 1..4 inputs".into());
                }
                if cmd["op"] == "serial_step" {
                    for t in ids {
                        tokens.push(target.step(t)?);
                    }
                } else {
                    (tokens, states) =
                        target.verify_chain(&ids, cmd["op"] == "verify" && ids.len() > 1)?;
                }
            }
            Some("reset") => target.reset()?,
            _ => return Err("unknown op".into()),
        }
        let elapsed = now.elapsed().as_secs_f64();
        if !states.len().is_multiple_of(8192) {
            return Err("wrong HC width".into());
        }
        writeln!(
            stdout,
            "{}",
            json!({"prompt":prompt,"tokens":tokens,"rows":states.len()/8192,"position":target.position(),"seconds":elapsed,"sample_times":intervals,"finish":finish})
        )?;
        for chunk in states.chunks(8192) {
            let mut bytes = [0; 32768];
            for (buf, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                buf.copy_from_slice(&x.to_le_bytes());
            }
            stdout.write_all(&bytes)?;
        }
        stdout.flush()?;
    }
    Ok(())
}
