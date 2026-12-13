//! CLI adapters over the shared Rust inference facade.
use anyhow::{Context, Result, bail};
use clap::Args;
use std::{
    io::{self, IsTerminal, Read, Write},
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};
use tritium_ai::{Artifact, Device, Model};

#[derive(Debug, Args)]
pub(crate) struct Source {
    /// Local GGUF, checkpoint directory or registered name.
    model: PathBuf,
    /// Override the Qwen4 original source directory.
    #[arg(long)]
    source: Option<PathBuf>,
    /// Use an existing file-backed INT8 PLE table directory.
    #[arg(long)]
    ple_int8: Option<PathBuf>,
}
impl Source {
    pub(crate) fn open(&self) -> Result<Artifact> {
        if self.source.is_none() && self.ple_int8.is_none() {
            return Ok(Artifact::open(&self.model)?);
        }
        Ok(Artifact::local(
            &self.model,
            self.source.as_deref(),
            self.ple_int8.as_deref(),
        )?)
    }
}

#[derive(Debug, Args)]
pub(crate) struct Options {
    #[command(flatten)]
    source: Source,
    /// auto, cpu, cuda or cuda:N.
    #[arg(long, default_value = "auto")]
    device: Device,
    /// Force a new local model even when a matching service exists.
    #[arg(long, conflicts_with = "connect")]
    direct: bool,
    /// Require a compatible managed instance.
    #[arg(long)]
    connect: bool,
    /// Limit total prompt and completion tokens.
    #[arg(long)]
    context: Option<usize>,
    /// Maximum generated tokens per response.
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(1..=4096))]
    max_tokens: u32,
}
impl Options {
    fn load(&self) -> Result<Model> {
        eprintln!("Checking model and tokenizer…");
        let artifact = self.source.open()?;
        self.load_artifact(artifact)
    }
    fn load_artifact(&self, artifact: Artifact) -> Result<Model> {
        let execution = if self.direct {
            tritium_ai::Execution::Direct
        } else if self.connect {
            tritium_ai::Execution::Connect
        } else {
            tritium_ai::Execution::Auto
        };
        let mut runtime = Model::builder().device(self.device).execution(execution);
        if let Some(ctx) = self.context {
            runtime = runtime.context_length(ctx)
        }
        eprintln!(
            "Loading {} ({})…",
            artifact.info().architecture,
            artifact.info().format
        );
        let model = runtime.open(artifact)?;
        eprintln!(
            "Loaded on {:?} · context {} tokens",
            model.device(),
            model.context_length()
        );
        Ok(model)
    }
}

pub(crate) fn doctor() {
    println!(
        "Tritium {} · {} {}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("CUDA compiled: {}", cfg!(feature = "cuda"));
    if let Ok(exe) = std::env::current_exe() {
        println!("Executable: {}", exe.display());
        let mut seen = std::collections::BTreeSet::new();
        if let Some(path) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path) {
                if let Ok(other) = dir.join("tritium").canonicalize()
                    && other.is_file()
                    && other != exe
                    && seen.insert(other.clone())
                {
                    eprintln!("Another tritium on PATH: {}", other.display());
                }
            }
        }
    }
    let cache = crate::pull::cache_root();
    println!("Model cache: {}", cache.display());
    #[cfg(target_os = "linux")]
    if let Ok(path) = std::path::absolute(&cache)
        && let Some(existing) = path.ancestors().find(|p| p.exists())
        && let Ok(stats) = rustix::fs::statvfs(existing)
    {
        println!(
            "Available cache space: {} MiB",
            stats.f_bavail.saturating_mul(stats.f_frsize) >> 20
        );
    }
    crate::backends::run();
    match tritium_ai::list_models() {
        Ok(names) => println!("Registered models: {}", names.len()),
        Err(e) => eprintln!("Model registry: {e}"),
    }
}

fn stream_text(text: &str) -> bool {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())
        .and_then(|_| out.flush())
        .is_ok()
}

fn request(prompt: Option<String>) -> Result<Option<String>> {
    if io::stdin().is_terminal() {
        return Ok(prompt);
    }
    let mut data = String::new();
    io::stdin().take((1 << 20) + 1).read_to_string(&mut data)?;
    if data.len() > 1 << 20 {
        bail!("stdin exceeds 1 MiB")
    }
    if data.is_empty() {
        return prompt
            .map(Some)
            .context("provide a prompt, pipe input or use chat");
    }
    Ok(Some(match prompt {
        Some(prefix) => format!("{prefix}\n{data}"),
        None => data,
    }))
}

pub(crate) fn run(options: Options, prompt: Option<String>, json: bool, chat: bool) -> Result<()> {
    let single = if chat { None } else { request(prompt)? };
    if single.as_ref().is_some_and(|s| s.trim().is_empty()) {
        bail!("empty prompt")
    }
    if single.is_none() && json {
        bail!("--json requires a prompt or stdin")
    }
    let model = options.load()?;
    let limit = options.max_tokens as usize;
    if let Some(text) = single {
        let response = model.stream(&text, limit, |s| json || stream_text(s))?;
        if json {
            println!("{}", serde_json::to_string(&response)?)
        } else {
            println!()
        }
        return Ok(());
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let cancelled = std::sync::Arc::new(AtomicBool::new(false));
    let signal = cancelled.clone();
    rt.spawn(async move {
        while tokio::signal::ctrl_c().await.is_ok() {
            signal.store(true, Ordering::Release)
        }
    });
    let mut session = model.chat();
    let mut stats = false;
    eprintln!("Type /help for commands. Ctrl+C cancels generation.");
    loop {
        if io::stdin().is_terminal() {
            eprint!("You › ");
            io::stderr().flush()?
        }
        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break;
        }
        let line = input.trim();
        if line.is_empty() {
            continue;
        }
        let (cmd, arg) = line.split_once(' ').unwrap_or((line, ""));
        cancelled.store(false, Ordering::Release);
        let check = || cancelled.load(Ordering::Acquire);
        match cmd {
            "/exit" => break,
            "/help" => eprintln!(
                "/help /info /stats /context /system TEXT /clear /retry /save FILE /load FILE /exit"
            ),
            "/info" => eprintln!(
                "{} · {} · {:?}",
                model.info().architecture,
                model.info().format,
                model.device()
            ),
            "/stats" => {
                stats = !stats;
                eprintln!("Statistics: {stats}")
            }
            "/context" => match session.tokens() {
                Ok(n) => eprintln!("{n}/{} tokens", model.context_length()),
                Err(e) => eprintln!("{e}"),
            },
            "/clear" => session.clear(),
            "/system" => session.set_system(arg),
            "/save" | "/load" => {
                let path = std::path::Path::new(arg);
                let result = if cmd == "/save" {
                    session.save(path)
                } else {
                    session.restore(path)
                };
                if let Err(e) = result {
                    eprintln!("{e}")
                }
            }
            _ if cmd.starts_with('/') && cmd != "/retry" => {
                eprintln!("Unknown command. Type /help.")
            }
            _ => {
                let response = if cmd == "/retry" {
                    session.retry(limit, stream_text, &check)
                } else {
                    session.stream(line, limit, stream_text, &check)
                };
                println!();
                match response {
                    Ok(r) if stats => eprintln!(
                        "{} tokens · {:.2}s · {}",
                        r.completion_tokens, r.elapsed_seconds, r.finish_reason
                    ),
                    Err(e) => eprintln!("{e}"),
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn idle_timeout(value: &str) -> Result<Option<std::time::Duration>> {
    if value == "forever" {
        return Ok(None);
    }
    let (digits, multiplier) = if let Some(v) = value.strip_suffix('m') {
        (v, 60)
    } else {
        (value.strip_suffix('s').unwrap_or(value), 1)
    };
    let seconds = digits
        .parse::<u64>()
        .context("use seconds, minutes (10m) or forever")?
        .checked_mul(multiplier)
        .context("idle duration too large")?;
    Ok(Some(std::time::Duration::from_secs(seconds)))
}

pub(crate) fn serve(
    mut options: Options,
    port: u16,
    detach: bool,
    keep_alive: Option<&str>,
) -> Result<()> {
    if options.connect {
        bail!("serve cannot connect to another service")
    }
    options.direct = true;
    let managed = std::env::var_os("TRITIUM_MANAGED_CHILD").is_some();
    if !managed && !detach && keep_alive.is_some() {
        bail!("--keep-alive requires --detach")
    }
    let ttl = idle_timeout(keep_alive.unwrap_or("10m"))?;
    #[cfg(not(target_os = "linux"))]
    if managed || detach {
        bail!("managed residency requires Linux")
    }
    #[cfg(not(target_os = "linux"))]
    let _ = ttl;
    let id = options
        .source
        .model
        .file_name()
        .and_then(|s| s.to_str())
        .context("a model name is required")?
        .to_owned();
    #[cfg(target_os = "linux")]
    if detach {
        use std::process::Command;
        if managed {
            bail!("recursive managed launch")
        }
        let artifact = options.source.open()?;
        let unit = format!(
            "tritium-{}",
            &blake3::hash(artifact.info().location.path.as_os_str().as_encoded_bytes()).to_hex()
                [..24]
        );
        let mut command = Command::new("systemd-run");
        command.args([
            "--user",
            "--collect",
            "--quiet",
            "--service-type=exec",
            "--expand-environment=no",
            "--same-dir",
            "--unit",
            &unit,
            "--setenv=TRITIUM_MANAGED_CHILD=1",
        ]);
        for key in [
            "XDG_CONFIG_HOME",
            "TRITIUM_AUTH_TOKEN",
            "TRITIUM_AUTH_TOKENS",
            "CUDA_VISIBLE_DEVICES",
            "TRITIUM_IMMA_TUNE",
            "XDG_CACHE_HOME",
            "RAYON_NUM_THREADS",
        ] {
            if std::env::var_os(key).is_some() {
                command.arg(format!("--setenv={key}"));
            }
        }
        command
            .arg("--")
            .arg(std::env::current_exe()?)
            .arg("--evidence")
            .arg("off")
            .arg("serve")
            .arg(&options.source.model)
            .arg("--port")
            .arg(port.to_string())
            .arg("--max-tokens")
            .arg(options.max_tokens.to_string())
            .arg("--keep-alive")
            .arg(keep_alive.unwrap_or("10m"))
            .arg("--device")
            .arg(match options.device {
                Device::Cpu => "cpu".into(),
                Device::Auto => "auto".into(),
                Device::Cuda(n) => format!("cuda:{n}"),
            });
        if let Some(n) = options.context {
            command.arg("--context").arg(n.to_string());
        }
        if let Some(p) = options.source.source {
            command.arg("--source").arg(p);
        }
        if let Some(p) = options.source.ple_int8 {
            command.arg("--ple-int8").arg(p);
        }
        if !command.status()?.success() {
            bail!("could not start {unit}. Check tritium ps and the user service manager")
        }
        eprintln!("Starting {id}. Check tritium ps or journalctl --user -u {unit}");
        return Ok(());
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
        let artifact = options.source.open()?;
        #[cfg(target_os = "linux")]
        let mut lease = if managed {
            Some(tritium_ai::managed::Lease::acquire(artifact.info())?)
        } else {
            None
        };
        let model = options.load_artifact(artifact)?;
        let mut cfg = tritium_serve::ServeConfig::default();
        cfg.model_id = id.clone();
        cfg.max_new_default = options.max_tokens as usize;
        cfg.qwen4_greedy = model.info().greedy_only;
        let limits = tritium_serve::RequestLimits {
            max_total_tokens: model.context_length(),
            ..Default::default()
        };
        #[cfg(unix)]
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        #[cfg(target_os = "linux")]
        let (generator, tok, template) = match &mut lease {
            Some(l) => l.start(
                model,
                id.clone(),
                listener.local_addr()?.port(),
                ttl,
                stop.clone(),
            )?,
            None => model.into_parts()?,
        };
        #[cfg(not(target_os = "linux"))]
        let (generator, tok, template) = model.into_parts()?;
        cfg.chat_template = template;
        let mut policy = tritium_serve::AdmissionPolicy::default();
        for key in ["TRITIUM_AUTH_TOKEN", "TRITIUM_AUTH_TOKENS"] {
            if let Ok(value) = std::env::var(key) {
                policy.bearer_tokens.extend(
                    value
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                );
            }
        }
        policy.rate_limit = Some(tritium_serve::PrincipalRateLimit {
            requests_per_minute: 120,
            burst: 8,
        });
        let (router, draining) =
            tritium_serve::build_router_governed(generator, tok, cfg, limits, policy)?;
        eprintln!("Serving {id} at http://{}/v1", listener.local_addr()?);
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                #[cfg(unix)]
                if let Ok(mut term) =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {},
                        _ = term.recv() => {},
                        _ = async {
                            while !stop.load(Ordering::Acquire) {
                                tokio::time::sleep(std::time::Duration::from_millis(100)).await
                            }
                        } => {}
                    }
                    stop.store(true, Ordering::Release);
                    draining.store(true, Ordering::Release);
                    return;
                }
                let _ = tokio::signal::ctrl_c().await;
                draining.store(true, Ordering::Release);
            })
            .await?;
        Ok(())
    })
}
