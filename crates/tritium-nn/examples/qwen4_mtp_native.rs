//! Private Rust/CUDA benchmark. Arguments: CHECKPOINT DRAFT P2_OR_DASH
//! TRACE REQUESTS BLOCKS DEPTH_OR_AUTO. Set TRITIUM_QWEN4_VERIFY=1. No Python IPC.
#[cfg(not(all(feature = "cuda", feature = "tokenizer")))]
fn main() {
    eprintln!("requires cuda,tokenizer");
    std::process::exit(2);
}
#[cfg(all(feature = "cuda", feature = "tokenizer"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}

#[cfg(all(feature = "cuda", feature = "tokenizer"))]
mod app {
    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use std::{fs, path::PathBuf, time::Instant};
    use tritium_nn::{
        ChatRenderOptions, HfJsonTokenizer, Qwen4MtpPolicy, Qwen4ResidentLoadOptions,
        Qwen4TernaryCheckpoint, Qwen4TernaryResident as Model, Tokenizer,
    };
    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    #[derive(Deserialize)]
    struct Prompt {
        id: String,
        messages: Vec<Message>,
        max_new_tokens: usize,
    }
    #[derive(Deserialize)]
    struct Message {
        role: String,
        content: String,
    }
    #[derive(Deserialize)]
    struct Trace {
        id: String,
        prompt: usize,
        tokens: Vec<u32>,
        hc: Vec<String>,
    }
    #[derive(Serialize)]
    struct Round {
        depth: usize,
        proposed: usize,
        accepted: usize,
        draft: f64,
        verify: f64,
        seconds: f64,
    }
    #[derive(Serialize)]
    struct Output {
        tokens: Vec<u32>,
        prompt: Vec<u32>,
        times: Vec<f64>,
        position: usize,
        seconds: f64,
        depth: usize,
        rounds: Vec<Round>,
    }

    fn stop(t: u32) -> bool {
        matches!(t, 248044 | 248046)
    }

    fn generate(
        model: &mut Model,
        tok: &HfJsonTokenizer,
        req: &Prompt,
        depth: usize,
        mut auto: Option<Qwen4MtpPolicy>,
    ) -> Result<Output> {
        let now = Instant::now();
        model.reset()?;
        let parts = req
            .messages
            .iter()
            .map(|x| (x.role.as_str(), x.content.as_str()))
            .collect::<Vec<_>>();
        let rendered = tok
            .render_chat_prompt_with_options(
                &parts,
                ChatRenderOptions::default().with_thinking(false),
                1 << 20,
            )?
            .ok_or("template absent")?;
        let prompt = tok.encode(&rendered)?;
        let cap = req.max_new_tokens;
        if prompt.is_empty() || cap == 0 || cap.saturating_add(prompt.len()) > 2048 || depth > 3 {
            return Err("invalid request".into());
        }
        let first = if auto.as_ref().map_or(depth, |p| p.depth(cap - 1)) == 0 {
            model.prefill(&prompt)?
        } else {
            model.prefill_mtp(&prompt)?
        };
        let mut tokens = vec![first];
        let mut times = vec![now.elapsed().as_secs_f64()];
        let mut rounds = Vec::new();
        let mut pending = 0;
        while tokens.len() < cap && !stop(*tokens.last().unwrap()) {
            let current = *tokens.last().unwrap();
            if let Some(policy) = &mut auto {
                let batch = policy.advance(model, &tokens[pending..], cap - tokens.len())?;
                pending = tokens.len();
                tokens.extend_from_slice(&batch.tokens);
                times.resize(tokens.len(), now.elapsed().as_secs_f64());
                rounds.push(Round {
                    depth: batch.depth,
                    proposed: batch.proposed,
                    accepted: batch.tokens.len() - 1,
                    draft: batch.draft_seconds,
                    verify: batch.seconds - batch.draft_seconds,
                    seconds: batch.seconds,
                });
                continue;
            }
            let k = depth.min(cap - tokens.len() - 1);
            if k == 0 {
                tokens.push(model.step(current)?);
                times.push(now.elapsed().as_secs_f64());
                continue;
            }
            let clock = Instant::now();
            let proposals = model.executor_mut().mtp_propose(&tokens[pending..], k)?;
            let draft = clock.elapsed().as_secs_f64();
            let mut input = [current; 4];
            input[1..1 + proposals.len()].copy_from_slice(&proposals);
            let ids = model.verify_mtp(&input[..1 + proposals.len()])?;
            let elapsed = clock.elapsed().as_secs_f64();
            if ids.is_empty()
                || ids.len() > 1 + proposals.len()
                || ids[..ids.len() - 1] != proposals[..ids.len() - 1]
                || ids[..ids.len() - 1].iter().copied().any(stop)
            {
                return Err("invalid accepted prefix".into());
            }
            pending = tokens.len();
            tokens.extend_from_slice(&ids);
            times.resize(tokens.len(), now.elapsed().as_secs_f64());
            rounds.push(Round {
                depth: k,
                proposed: proposals.len(),
                accepted: ids.len() - 1,
                draft,
                verify: elapsed - draft,
                seconds: elapsed,
            });
        }
        let position = model.position();
        if position != prompt.len() + tokens.len() - 1 || tokens.len() > cap {
            return Err("wrong consumed position".into());
        }
        Ok(Output {
            tokens,
            prompt,
            times,
            position,
            seconds: now.elapsed().as_secs_f64(),
            depth,
            rounds,
        })
    }
    fn signature(o: &Output) -> (&[u32], &[u32], usize) {
        (&o.prompt, &o.tokens, o.position)
    }

    fn hc_hash(row: &[f32]) -> String {
        let mut bytes = [0u8; 32768];
        for (buf, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(row) {
            buf.copy_from_slice(&x.to_le_bytes());
        }
        blake3::hash(&bytes).to_string()
    }

    fn check(model: &mut Model, trace: &Trace) -> Result<()> {
        if trace.prompt == 0
            || trace.tokens.len() <= trace.prompt
            || trace.tokens.len() > 2048
            || trace.tokens.len() != trace.hc.len() + 1
        {
            return Err("invalid trace dimensions".into());
        }
        model.reset()?;
        let mut proposed = Vec::new();
        // Only diagnostic oracle replay reads HC rows. Never in timed generation.
        for (i, chunk) in trace.tokens[..trace.hc.len()].chunks(4).enumerate() {
            let (ids, hc) = model.verify_chain(chunk, false)?;
            if ids.len() != chunk.len() || hc.len() != 8192 * chunk.len() {
                return Err("invalid verification shape".into());
            }
            for (j, h) in hc.as_chunks::<8192>().0.iter().enumerate() {
                let pos = 4 * i + j;
                if hc_hash(h) != trace.hc[pos]
                    || (pos + 1 >= trace.prompt && ids[j] != trace.tokens[pos + 1])
                {
                    return Err(format!("{} diverged on row {pos}", trace.id).into());
                }
            }
        }
        model.reset()?;
        let first = model.prefill_mtp(&trace.tokens[..trace.prompt])?;
        if first != trace.tokens[trace.prompt] {
            return Err("first token differs".into());
        }
        for i in trace.prompt..trace.tokens.len() - 1 {
            let token = trace.tokens[i];
            let guesses = model.executor_mut().mtp_propose(&[token], 1)?;
            proposed.push(guesses.first().copied());
            if model.verify_mtp(&[token])? != [trace.tokens[i + 1]] {
                return Err("forced continuation differs".into());
            }
        }
        println!(
            "{}",
            json!({"stage":"oracle","id":trace.id,"rows":trace.hc.len(),"guesses":proposed})
        );
        Ok(())
    }

    pub(super) fn run() -> Result<()> {
        let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
        if args.len() != 7 {
            return Err("CHECKPOINT DRAFT P2_OR_DASH TRACE REQUESTS BLOCKS DEPTH".into());
        }
        let blocks = args[5].to_str().ok_or("blocks")?.parse::<usize>()?;
        let adaptive = args[6].as_os_str() == "auto";
        let depth = if adaptive {
            0
        } else {
            args[6].to_str().ok_or("depth")?.parse::<usize>()?
        };
        if !(1..=5).contains(&blocks) || (!adaptive && !(1..=3).contains(&depth)) {
            return Err("blocks 1..5, depth 1..3 or auto".into());
        }
        let requests: Vec<Prompt> = fs::read_to_string(&args[4])?
            .lines()
            .map(serde_json::from_str)
            .collect::<std::result::Result<_, _>>()?;
        let traces: Vec<Trace> = fs::read_to_string(&args[3])?
            .lines()
            .map(serde_json::from_str)
            .collect::<std::result::Result<_, _>>()?;
        if requests.is_empty() || traces.is_empty() {
            return Err("empty inputs".into());
        }
        let start = Instant::now();
        let ck = Qwen4TernaryCheckpoint::open(&args[0], None)?;
        let tok = HfJsonTokenizer::from_chat_files(&ck.source().join("tokenizer-compat"), 248320)?;
        let cuda = tritium_cuda::CudaBackend::new(0)?;
        let opts = Qwen4ResidentLoadOptions {
            max_context: 2048,
            capture_layers: false,
            layers: None,
        };
        let mut model = Model::load(&ck, &cuda, None, &opts)?;
        let target_load = start.elapsed().as_secs_f64();
        let child = (args[2].as_os_str() != "-").then_some(args[2].as_path());
        model.attach_mtp(&cuda, &args[1], child)?;
        println!(
            "{}",
            json!({"stage":"ready","target_load":target_load,"load":start.elapsed().as_secs_f64(),"compact":child.is_some(),"depth":depth,"adaptive":adaptive})
        );
        for trace in &traces {
            check(&mut model, trace)?;
        }
        let mut costs: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());
        for query in [
            "Give a four line poem about the ocean.",
            "Output the first 25 square numbers separated by spaces.",
            "Write a function to compute the sum of squares in Rust.",
        ] {
            let req = Prompt {
                id: "control".into(),
                messages: vec![Message {
                    role: "user".into(),
                    content: query.into(),
                }],
                max_new_tokens: 40,
            };
            let plain = generate(&mut model, &tok, &req, 0, None)?;
            costs[0].extend(plain.times.windows(2).map(|t| t[1] - t[0]));
            for (k, samples) in costs.iter_mut().enumerate().skip(1) {
                let trial = generate(&mut model, &tok, &req, k, None)?;
                samples.extend(
                    trial
                        .rounds
                        .iter()
                        .filter(|r| r.depth == k)
                        .map(|r| r.seconds),
                );
                if signature(&plain) != signature(&trial) {
                    return Err(format!("warmup mismatch at depth {k}").into());
                }
                println!(
                    "{}",
                    json!({"stage":"warmup","depth":k,"serial":plain.seconds,"trial":trial.seconds})
                );
            }
        }
        let costs = costs.map(|mut samples| {
            samples.sort_by(f64::total_cmp);
            if samples.len() < 8 {
                0.0
            } else {
                samples[samples.len() / 2]
            }
        });
        let policy = Qwen4MtpPolicy::calibrated(costs);
        if adaptive {
            println!(
                "{}",
                json!({"stage":"calibration","costs":costs,"initial":policy.depth(128)})
            );
        }
        let mut refs = Vec::new();
        for block in 0..blocks {
            for (leg, k) in [0, depth, depth, 0].into_iter().enumerate() {
                for (i, request) in requests.iter().enumerate() {
                    let auto = adaptive && matches!(leg, 1 | 2);
                    let result = generate(&mut model, &tok, request, k, auto.then_some(policy))?;
                    let mut row = serde_json::to_value(&result)?;
                    row["adaptive"] = json!(auto);
                    row["id"] = json!(request.id);
                    row["stage"] = json!("bench");
                    row["block"] = json!(block);
                    row["leg"] = json!(leg);
                    println!("{row}");
                    if block == 0 && leg == 0 {
                        refs.push(result);
                    } else if signature(&refs[i]) != signature(&result) {
                        return Err(format!("divergence {} {block}/{leg}", request.id).into());
                    }
                }
                eprintln!("block {block} leg {leg} depth {k}");
            }
        }
        println!(
            "{}",
            json!({"stage":"complete","blocks":blocks,"requests":requests.len()})
        );
        Ok(())
    }
}
