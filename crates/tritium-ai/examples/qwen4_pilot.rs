//! Internal development probe for plan 0060. JSONL on stdin and stdout.
//! Use the public direct generation path, including rendering and detokenization.
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::time::Instant;
use tritium_ai::{Artifact, ChatMessage, Device, Execution, Model};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    messages: Vec<ChatMessage>,
    max_new_tokens: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let checkpoint = PathBuf::from(args.next().ok_or("expected checkpoint directory")?);
    let table = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err("expected CHECKPOINT [INT8_TABLE]".into());
    }
    let start = Instant::now();
    let artifact = Artifact::local(&checkpoint, None, table.as_deref())?;
    if artifact.info().architecture != "Qwen4-35B-A3B" {
        return Err("expected Qwen4-35B-A3B".into());
    }
    let inspect = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let model = Model::builder()
        .device(Device::Cuda(0))
        .execution(Execution::Direct)
        .context_length(2048)
        .open(artifact)?;
    let load = start.elapsed().as_secs_f64();
    // A separate benchmark regime, never an implicit change to Model::load.
    // Read sequentially after checkpoint upload so loading cannot evict the
    // table again. No mlock and no system-wide page cache manipulation.
    let pre_read = if let Some(expected) = std::env::var_os("TRITIUM_PILOT_PRE_READ") {
        let start = Instant::now();
        let mut file = std::fs::File::open(
            table
                .ok_or("expected INT8 table")?
                .join("ple-int8.safetensors"),
        )?;
        let mut buffer = vec![0u8; 4 << 20];
        let mut hash = blake3::Hasher::new();
        let mut bytes = 0u64;
        loop {
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
            bytes += n as u64;
        }
        if bytes != file.metadata()?.len() {
            return Err("incomplete INT8 table read".into());
        }
        let digest = hash.finalize().to_hex().to_string();
        if expected != std::ffi::OsStr::new(&digest) {
            return Err("INT8 table digest mismatch".into());
        }
        Some(
            json!({"seconds":start.elapsed().as_secs_f64(), "bytes":bytes,
            "blake3":digest}),
        )
    } else {
        None
    };
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{}",
        json!({"event":"ready", "info":model.info(), "device":model.device(),
        "context":model.context_length(), "inspect_seconds":inspect,"load_seconds":load,"pre_read":pre_read})
    )?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let request: Request = serde_json::from_str(&line?)?;
        let mut first_visible = None;
        let start = Instant::now();
        let result = model.respond(
            &request.messages,
            request.max_new_tokens,
            |text| {
                if !text.is_empty() && first_visible.is_none() {
                    first_visible = Some(start.elapsed().as_secs_f64());
                }
                true
            },
            &|| false,
        )?;
        writeln!(
            out,
            "{}",
            json!({"event":"response","id":request.id,"result":result,
            "first_visible_seconds":first_visible})
        )?;
        out.flush()?;
    }
    Ok(())
}
