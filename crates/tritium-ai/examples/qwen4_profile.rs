//! Internal plan 0061 probe. Run from a checkout with the ADR 0195 T2 reader.
//! Emits JSONL events; only the final 'complete' event means a successful run.
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tritium_ai::Artifact;
use tritium_cuda::{CudaBackend, Qwen4ResidentProfile};
use tritium_nn::{
    ChatRenderOptions, HfJsonTokenizer, Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint,
    Qwen4TernaryResident, Tokenizer,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PROMPT: &str = "Count from 1 to 200 in decimal, one number per line. No other text.";
const STEPS: usize = 128;
const CONTEXT: usize = 2048;

fn emit_phases(kind: &str, trial: usize, tokens: usize, (phases, total): Qwen4ResidentProfile) {
    let events: Vec<_> = phases
        .into_iter()
        .map(|(phase, ms, ops)| json!({"phase":format!("{phase:?}"),"ms":ms,"ops":ops}))
        .collect();
    println!(
        "{}",
        json!({"event":"eager","kind":kind,"trial":trial,
        "tokens":tokens,"total_ms":total,"phases":events})
    );
}

fn decode(
    model: &mut Qwen4TernaryResident,
    prompt: &[u32],
    trial: usize,
    reference: Option<&[u32]>,
) -> Result<Vec<u32>> {
    model.reset()?;
    let mut ids = Vec::with_capacity(STEPS);
    let mut step_us = Vec::with_capacity(STEPS - 1);
    let start = Instant::now();
    let mut token = model.prefill(prompt)?;
    let first_s = start.elapsed().as_secs_f64();
    ids.push(token);
    let decode_start = Instant::now();
    for _ in 1..STEPS {
        let t = Instant::now();
        token = model.step(token)?;
        step_us.push(t.elapsed().as_secs_f64() * 1e6);
        ids.push(token);
    }
    let decode_s = decode_start.elapsed().as_secs_f64();
    if ids.iter().any(|t| matches!(*t, 248044 | 248046)) || reference.is_some_and(|r| r != ids) {
        return Err("unexpected stop or greedy token mismatch".into());
    }
    println!(
        "{}",
        json!({"event":"decode","trial":trial,"first_s":first_s,
        "decode_s":decode_s,"step_us":step_us,"ids":ids})
    );
    Ok(ids)
}

fn prefill_sweep(model: &mut Qwen4TernaryResident, prompt: &[u32]) -> Result<()> {
    for n in [16, 128, 512, 2048] {
        let ids: Vec<_> = prompt.iter().copied().cycle().take(n).collect();
        let mut expected = None;
        for trial in 0..4 {
            model.reset()?;
            let tick = Instant::now();
            let (x, ple) = model.gather_rows(&ids)?;
            let gather_s = tick.elapsed().as_secs_f64();
            if x.len() != 2048 * n || ple.len() != 2048 * n {
                return Err("unexpected embedding dimensions".into());
            }
            let executor = model.executor_mut();
            let last = (n - 1) * 2048;
            let tick = Instant::now();
            executor.feed_rows(&x[..last], Some(&ple[..last]))?;
            // Includes upload and a synchronizing token read, unlike a launch-only timer.
            let next = executor.step(&x[last..], Some(&ple[last..]))?;
            let executor_s = tick.elapsed().as_secs_f64();
            if expected.replace(next).is_some_and(|first| first != next) {
                return Err("prefill next token mismatch".into());
            }
            println!(
                "{}",
                json!({"event":"prefill","tokens":n,"trial":trial,
                "gather_s":gather_s,"executor_s":executor_s,"next":next})
            );
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(args.next().ok_or("expected checkpoint")?);
    let id = args.next().ok_or("expected local_id from tritium show")?;
    if args.next().is_some() || std::env::var_os("TRITIUM_QWEN4_BATCHED_PREFILL").is_some() {
        return Err("expected CHECKPOINT LOCAL_ID and default prefill".into());
    }
    let started = Instant::now();
    let info = Artifact::open(&path)?.info().clone();
    if info.format != "P2 + Q8 + T2"
        || info.layers != 40
        || info.context_limit != CONTEXT
        || info.embedding_bytes != 10_880_243_712
        || info.location.ple_int8.is_some()
        || id.to_str() != Some(info.local_id.as_str())
    {
        return Err("expected the pinned P2 + Q8 + T2 artifact".into());
    }
    let ckpt = Qwen4TernaryCheckpoint::open(&info.location.path, None)?;
    let tok = HfJsonTokenizer::from_chat_files(
        &ckpt.source().join("tokenizer-compat"),
        ckpt.text().vocab_size as usize,
    )?;
    let rendered = tok
        .render_chat_prompt_with_options(
            &[("user", PROMPT)],
            ChatRenderOptions::default().with_thinking(false),
            1 << 20,
        )?
        .ok_or("missing template")?;
    let prompt = tok.encode(&rendered)?;
    if prompt.len() != 44 {
        return Err("not the 44-token plan 0060 prompt".into());
    }
    let inspect_s = started.elapsed().as_secs_f64();
    let t = Instant::now();
    let cuda = CudaBackend::new(0)?;
    let (identity, memory) = cuda.start_memory_telemetry()?;
    let free = memory.sample_synchronized()?.device_free_bytes;
    if free < 18 << 30 {
        return Err("less than 18 GiB free".into());
    }
    println!(
        "{}",
        json!({"event":"start","info":info,"prompt":prompt,"inspect_s":inspect_s,
        "cuda_init_s":t.elapsed().as_secs_f64(),"device":identity.device_name,
        "pci":identity.pci_bus_id,"free_before":free})
    );
    let t = Instant::now();
    let mut model = Qwen4TernaryResident::load(
        &ckpt,
        &cuda,
        None,
        &Qwen4ResidentLoadOptions {
            max_context: CONTEXT,
            capture_layers: false,
            layers: None,
        },
    )?;
    let after = memory.sample_synchronized()?;
    println!(
        "{}",
        json!({"event":"loaded","load_s":t.elapsed().as_secs_f64(),
        "ops":model.executor().launches_per_step(),"free_after":after.device_free_bytes,
        "pool_high":after.pool_used_high_water_bytes,"batched":model.executor().batched_prefill()})
    );
    let reference = decode(&mut model, &prompt, 0, None)?;
    println!("{}", json!({"event":"text","text":tok.decode(&reference)?}));
    for trial in 1..=5 {
        decode(&mut model, &prompt, trial, Some(&reference))?;
    }
    prefill_sweep(&mut model, &prompt)?;
    let chunk: Vec<_> = prompt.iter().copied().cycle().take(256).collect();
    for trial in 0..5 {
        model.reset()?;
        let next = model.prefill(&prompt)?;
        emit_phases("decode", trial, 1, model.profile_step(next)?);
        model.reset()?;
        emit_phases(
            "prefill",
            trial,
            chunk.len(),
            model.profile_prefill(&chunk)?,
        );
    }
    if Artifact::open(&path)?.info() != &info {
        return Err("model changed during profile".into());
    }
    println!(
        "{}",
        json!({"event":"complete","elapsed_s":started.elapsed().as_secs_f64(),
        "pool_high":memory.sample_synchronized()?.pool_used_high_water_bytes})
    );
    Ok(())
}
