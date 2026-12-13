//! The `tritium` command-line tool.
//!
//! One binary with subcommands grouped by concern:
//! - **inspect / list-backends / generate** — parse a GGUF and print its
//!   metadata + tensor table, enumerate the discovered compute backends,
//!   greedily decode from a reproducible JSON token file.
//! - **pull** — fetch GGUF models from the HuggingFace hub into the shared
//!   local cache (resumable).
//! - **report** — the reproducible benchmark/validation reports
//!   (`sparsity`, `decode`, `ttft`, `compare`, `parity`, `salt`,
//!   `salt-model`) that every docs/BENCHMARKS.md number reproduces from.
//! - **repack / transport / convert / quantize** — ternary container
//!   repacking, the seekable outer transport, HF→ternary conversion, and
//!   SALT quantization.
//! - **campaign / salt / release** — offline teacher targets, resumable
//!   SALT V2 synthesis workflows, and release-candidate verification.
//!
//! - **run / chat / serve** — share text generation, aliases, and an optional
//!   managed instance. The standalone deployment server remains available.
//!
//! Errors are surfaced through [`anyhow`]: a missing, short, or corrupt GGUF file
//! prints a clean message and exits non-zero rather than panicking.

// `tritium_cpu` is otherwise unused by name here; the `as _` import forces it to be
// linked so its `linkme` self-registration into `tritium_runtime::BACKENDS` is
// present and `list-backends` can see the `cpu` backend.
use tritium_cpu as _;
#[cfg(feature = "cuda")]
use tritium_cuda as _;
// Same force-link for the non-NVIDIA backends: `list-backends` and
// `report --backend {wgpu,rocm}` resolve names out of the linkme-populated runtime
// registry, and an entry only exists if the backend crate is linked into this
// binary. Without these two lines an AMD box reports only `cpu` however the GPU
// crates were built (issue #4).
#[cfg(feature = "metal")]
use tritium_metal as _;
#[cfg(feature = "rocm")]
use tritium_rocm as _;
#[cfg(feature = "wgpu")]
use tritium_wgpu as _;

use anyhow::Context as _;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

mod backends;
mod campaign;
#[cfg(feature = "cuda")]
mod campaign_artifact;
#[cfg(feature = "nccl")]
mod campaign_world;
mod convert;
mod convert_plan;
mod evidence;
mod generate;
#[cfg(feature = "cuda")]
mod hestia_gate;
mod hex;
mod inspect;
mod inspect_trit;
mod local;
mod migrate;
#[cfg(feature = "cuda")]
mod nvml_probe;
mod pull;
mod qtea_campaign;
mod quantize;
mod quantize_ladder;
mod release;
mod repack;
mod report;
mod salt;
mod stage7_evidence;
mod stage_input;
mod transport;

/// BitNet 2B4T uses the LLaMA-3 tokenizer, whose end-of-text token is `128001`.
/// Used as the default stop token for `generate` when `--eos` is not given.
const DEFAULT_EOS: u32 = 128_001;

/// `tritium`: run, chat with, serve and convert local ternary models.
#[derive(Parser, Debug)]
#[command(
    name = "tritium",
    about = "Run, chat with, serve and convert local ternary models.",
    version
)]
struct Cli {
    /// Evidence detail level. Events go to stderr unless `--evidence-out` is supplied.
    #[arg(long, global = true, value_enum, default_value_t = evidence::EvidenceMode::Summary)]
    evidence: evidence::EvidenceMode,
    /// Write evidence JSONL to a new file instead of stderr; existing files are never replaced.
    #[arg(long, global = true)]
    evidence_out: Option<PathBuf>,
    /// Stable identifier for this evidence run; required by deterministic mode.
    #[arg(long, global = true)]
    run_id: Option<String>,
    /// The subcommand to run.
    #[command(subcommand)]
    command: Command,
}

/// The `tritium` subcommands.
#[derive(Subcommand, Debug)]
enum Command {
    /// Check the CLI build and available devices.
    Doctor,
    /// List managed models and their residency.
    #[cfg(target_os = "linux")]
    Ps,
    /// Ask a locally managed instance to drain and stop.
    #[cfg(target_os = "linux")]
    Stop { name: String },
    /// Register local weights by reference without copying them.
    Add {
        name: String,
        #[command(flatten)]
        location: local::Source,
    },
    /// List registered model names.
    List,
    /// Forget an alias without deleting weights.
    Remove { name: String },
    /// Inspect local checkpoint metadata and dependencies without GPU allocation.
    Show {
        #[command(flatten)]
        location: local::Source,
    },
    /// Hash the full local inventory. Supply --expected to check a trusted BLAKE3 digest.
    Verify {
        #[command(flatten)]
        location: local::Source,
        #[arg(long)]
        expected: Option<String>,
    },
    /// Generate from a prompt or stdin. On an interactive terminal, open chat.
    Run {
        #[command(flatten)]
        options: local::Options,
        prompt: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Start a streaming conversation. Type /help for commands.
    Chat {
        #[command(flatten)]
        options: local::Options,
    },
    /// Serve a local text model over the OpenAI chat completions protocol.
    Serve {
        #[command(flatten)]
        options: local::Options,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Run under the Linux user service manager.
        #[arg(long)]
        detach: bool,
        /// Unload idle weights after 10m, 30s, 0 or forever (managed mode).
        #[arg(long)]
        keep_alive: Option<String>,
    },
    /// Explicit experimental QTEA inspection and unqualified candidate fitting.
    Qtea {
        #[command(subcommand)]
        qtea: qtea_campaign::QteaCommand,
    },
    /// Import legacy originals and replay their actual prepared evidence.
    Migrate {
        #[command(subcommand)]
        migrate: migrate::MigrateCommand,
    },
    /// Parse a GGUF file and print its version, metadata, and tensor table.
    Inspect {
        /// Path to the `.gguf` file to inspect.
        path: PathBuf,
    },
    /// Prepare an actual typed text source without loading backend weights.
    InspectTrit {
        #[command(flatten)]
        args: Box<inspect_trit::InspectTritArgs>,
    },
    /// List every backend the runtime discovered, with its capabilities.
    ListBackends,
    /// Build offline teacher targets or run a resumable packed-SALT campaign.
    Campaign {
        /// Campaign operation.
        #[command(subcommand)]
        campaign: campaign::CampaignCommand,
    },
    /// Admit sources and run resumable SALT V2 synthesis workflows.
    Salt {
        /// SALT V2 operation.
        #[command(subcommand)]
        salt: salt::SaltCommand,
    },
    /// Download a GGUF model from the HuggingFace hub into the local cache
    /// (~/.cache/tritium-models; override with TRITIUM_MODEL_DIR or the
    /// legacy TRITIUM_MODEL_CACHE — the same directory the report/bench
    /// harnesses read). Gated repos need HF_TOKEN. Resumes partial
    /// downloads on re-run.
    Pull {
        /// Hub repo, `owner/name` (e.g. `microsoft/bitnet-b1.58-2B-4T-gguf`).
        repo: String,
        /// Which file to pull when the repo holds several .gguf files.
        #[arg(long)]
        file: Option<String>,
        /// Git revision (branch, tag or commit) to pull from.
        #[arg(long, default_value = "main")]
        revision: String,
    },
    /// Load a model and greedily generate from exact token IDs or its own tokenizer.
    #[command(group(clap::ArgGroup::new("joined_generation")
        .args(["original_captured_stage"])
        .requires_all(["model", "conversion_evidence", "level", "max_payload_bytes", "eos"])))]
    #[command(group(clap::ArgGroup::new("admitted_generation").args(["typed", "qtea"])))]
    Generate {
        /// A `.gguf` file, a legacy converted directory, or explicit joined C `.trit`.
        #[arg(
            long,
            alias = "input",
            required_unless_present_any = ["typed", "qtea"],
            conflicts_with_all = ["typed", "qtea"]
        )]
        model: Option<PathBuf>,
        /// Shared typed load JSON; requires encoded resource admission and explicit EOS.
        #[arg(long, requires = "eos", conflicts_with = "original_captured_stage")]
        typed: Option<PathBuf>,
        /// Explicit scalar-host QTEA load JSON (requires host-qtea build feature).
        #[arg(long, requires = "eos", conflicts_with = "original_captured_stage")]
        qtea: Option<PathBuf>,
        /// Backend for explicit generation (QTEA only accepts cpu).
        #[arg(long, requires = "admitted_generation")]
        backend: Option<String>,
        /// Explicit original-captured joined admission; ordinary readers never unwrap it.
        #[command(flatten)]
        joined: Box<generate::JoinedArgs>,
        /// Path to a JSON file holding the input token IDs, e.g. `[1, 128000, 9906]`. The
        /// reproducible path: no tokenizer is consulted, so the same ids always go in and out.
        #[arg(long, conflicts_with = "prompt", required_unless_present = "prompt")]
        tokens: Option<PathBuf>,
        /// Text prompt, tokenized with the MODEL'S OWN tokenizer (`tokenizer.json` in a
        /// `tritium convert` directory, or the BPE embedded in a GGUF). Token ids are only
        /// meaningful relative to the vocabulary that produced them, so there is no fallback.
        #[arg(long, conflicts_with = "tokens")]
        prompt: Option<String>,
        /// Maximum number of new tokens to generate.
        #[arg(long, default_value_t = 16)]
        max_new: usize,
        /// Decode greedily — the only strategy this subcommand implements.
        /// `--greedy=false` is REJECTED (sampling lives in `tritium-serve`'s
        /// OpenAI API); the flag exists so scripts can be explicit.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        greedy: bool,
        /// Stop token ID; legacy defaults to 128001, joined mode requires an explicit policy.
        #[arg(long)]
        eos: Option<u32>,
    },
    /// Emit reproducible benchmark/validation reports.
    Report {
        /// The report to run.
        #[command(subcommand)]
        report: ReportCommand,
    },
    /// Inspect and verify immutable release-candidate inputs.
    Release {
        /// Release evidence operation.
        #[command(subcommand)]
        release: release::ReleaseCommand,
    },
    /// Inspect and verify canonical, hash-chained evidence JSONL.
    Evidence {
        /// Evidence operation.
        #[command(subcommand)]
        evidence: evidence::EvidenceCommand,
    },
    /// Repack ternary GGUF tensors while preserving dequantized weight values.
    Repack {
        /// Path to source `.gguf` (I2_S, standard Q2_0, TQ1_0 or TQ2_0 tensors).
        #[arg(long, alias = "model")]
        input: PathBuf,
        /// Path to write the repacked `.gguf`.
        #[arg(long, alias = "out")]
        output: PathBuf,
        /// Target ternary format.
        #[arg(long, value_enum)]
        to: repack::RepackTarget,
    },
    /// Pack or restore a seekable outer transport without changing resident-byte accounting.
    Transport {
        /// Transport operation.
        #[command(subcommand)]
        transport: transport::TransportCommand,
    },
    /// Convert a Hugging Face fp model directory to a ready-to-run ternary model directory.
    ///
    /// Unlike `quantize`, this loads the whole model, so it can run the activation-aware salience
    /// fold (`--calib`) — the lever every published SALT number was measured under — and it writes
    /// the folded norms alongside the bundle. Writing only a bundle would produce a model whose
    /// weights carry the fold and whose norms do not.
    #[command(group(clap::ArgGroup::new("conversion_source")
        .args(["source_shard", "original_captured_stage"])
        .requires("conversion_plan")
        .multiple(false)))]
    #[command(group(clap::ArgGroup::new("conversion_plan")
        .args(["plan", "calibrated_plan", "owner_plan"])
        .multiple(false)
        .conflicts_with_all(["model", "calib", "calib_tokens", "fold_alpha",
            "no_rotation", "activation_aware", "gptq_decay", "gptq_scale_refit",
            "gptq_decay_ramp", "dense_container", "planes", "group", "grid"])))]
    Convert {
        /// Hugging Face model directory (config.json + safetensors shards).
        #[arg(long, alias = "input", required_unless_present = "conversion_plan")]
        model: Option<PathBuf>,
        /// Explicit typed-plan conversion through the shared engine (ADR0063 candidate).
        #[command(flatten)]
        plan: Box<convert_plan::PlanArgs>,
        /// New output directory: legacy files, or model.trit + evidence.jsonl with --plan.
        #[arg(long, alias = "output")]
        out: PathBuf,
        /// Calibration corpus for the salience fold: either a corpus JSON with a `train_ids`
        /// array, or a UTF-8 text file tokenized with the model's own tokenizer. Without it the
        /// fold is skipped and the result matches `tritium quantize`.
        #[arg(long)]
        calib: Option<PathBuf>,
        /// Calibration tokens to use (rounded down to whole 512-token windows).
        #[arg(long, default_value_t = 4096)]
        calib_tokens: usize,
        /// Salience-fold strength. 0.75 is the value every published SALT number used.
        ///
        /// Requires `--calib`, because there is no salience to fold without activation statistics.
        /// Pass `--fold-alpha 0` to convert without it.
        ///
        /// The fold is **conditional on rotation**, not independent of it. Measured on
        /// SmolLM2-135M, WikiText-2 full 32,768-token split, all four corners:
        ///
        /// | config | T=3 | T=4 |
        /// |---|---|---|
        /// | fold + rotation (the default) | **1.071x** | **1.013x** |
        /// | rotation only | 1.167x | 1.018x |
        /// | fold only | 1.297x | 1.029x |
        /// | neither | 1.246x | 1.023x |
        ///
        /// Read the third row against the fourth: with no Hadamard the fold makes the artifact
        /// WORSE, because it deliberately distorts weights (51% worse weight-space error) to
        /// protect the channels activations excite, and the rotation is what re-conditions that
        /// distortion for the ladder's rigid 1/3 spacing. So `--no-rotation --fold-alpha 0.75` is
        /// the worst of the four and prints a warning; rotation is on by default, which is why
        /// this is 0.75 again.
        #[arg(long, default_value_t = 0.75)]
        fold_alpha: f64,
        /// Fit in the original basis instead of the Hadamard-rotated one.
        ///
        /// Rotation is on by default because it is worth **21.1% at T=3** (1.071x fp against
        /// 1.297x) and because the salience fold depends on it — the fold deliberately distorts
        /// weights and the Hadamard is what re-conditions them for the ladder's rigid 1/3 spacing.
        /// A rotated artifact is a version-2 bundle, which readers that cannot rotate reject
        /// outright rather than silently computing `W·H·x`. Pass this only to reproduce the old
        /// unrotated artifact.
        #[arg(long)]
        no_rotation: bool,
        /// Choose each weight's code in the ACTIVATION metric instead of rounding to the nearest
        /// ladder point.
        ///
        /// Rounding minimizes `‖W − Ŵ‖²`, but the loss sees `W·x`, not `W`. This fits
        /// `‖(W − Ŵ)·X‖²` with GPTQ error compensation, a discrete search over the trit moves, and
        /// closed-form refits of each group's step. Same bits, same container, same file size.
        ///
        /// Measured on SmolLM2-135M at T=3: **−0.64% perplexity**. Requires `--calib`, and costs one
        /// Gram per projection input plus a fit per tensor, so conversion takes markedly longer.
        ///
        /// Give it as much calibration text as you can spare: this family is limited by Gram
        /// estimation, not by the fitter. A Gram from fewer tokens than a projection's input width
        /// is rank-deficient by construction and makes the fit WORSE.
        #[arg(long)]
        activation_aware: bool,
        /// How much of each column's rounding error `--activation-aware` propagates forward.
        ///
        /// `auto` (the default) sets it per tensor from the calibration size and the tensor's
        /// input width: a Gram estimated from few tokens relative to its width is rank-deficient,
        /// and pushing its full correction into later columns then does harm. Measured on
        /// SmolLM2-135M at the default 4,096 calibration tokens, decay takes GPTQ's gain at T=2
        /// from −2.5% to −9.8%, and at 2,048 tokens it turns a +4.6% loss into a −7.4% gain.
        /// Through this command and `ModelRunner` (T=3, g256, rotated, 4,096 tokens): nearest
        /// point 30.3090, plain GPTQ 30.2738, auto decay 30.1105 — −0.54% against plain GPTQ.
        /// Pass `1` for plain GPTQ.
        #[arg(long, default_value = "auto", value_parser = parse_decay)]
        gptq_decay: DecayArg,
        /// Where to perform the one-scale-per-group GPTQ scale refit.
        ///
        /// `post-pass` is the existing default. `in-loop` refits a completed group before
        /// propagating errors into later groups; it is an experimental L-C arm and requires
        /// `--activation-aware`.
        #[arg(long, value_enum, default_value_t = ScaleRefitArg::PostPass)]
        gptq_scale_refit: ScaleRefitArg,
        /// Ramp the decay over the column order — full propagation at the first column, the decay
        /// only at the last — instead of applying it uniformly. Wins by a further ~1% at 16k
        /// calibration tokens and loses at 4k; leave it off unless calibration is generous.
        #[arg(long)]
        gptq_decay_ramp: bool,
        /// Write the padded TQ2_0 bundle instead of the entropy-coded `TSLJ` one.
        ///
        /// The loaded model is identical either way: `TSLJ` decodes to byte-identical TQ2_0 rows at
        /// load. Only the file differs. On a T=3 SmolLM2-135M the padded bundle is 7.965 bpw and
        /// `TSLJ` is 4.577 — TQ2_0 stores a trit in 2 bits where log2(3) suffices and pads every
        /// row to whole 256-trit blocks. Use this only for a consumer that reads TQ2_0 files.
        #[arg(long)]
        dense_container: bool,
        /// Plane count. 4 measures 1.024x fp on SmolLM2-360M without any fold; 3 measures 1.335x.
        #[arg(long, default_value_t = 4)]
        planes: usize,
        /// Scale-group width. Must be a multiple of 256 (one f16 scale per TQ2_0 block).
        #[arg(long, default_value_t = 256)]
        group: usize,
        /// Delta candidates per group for the ladder's `s0` grid search.
        #[arg(long, default_value_t = 16)]
        grid: usize,
    },
    /// Quantize through an explicit typed model plan, or write a legacy SALT bundle.
    #[command(group(clap::ArgGroup::new("conversion_source")
        .args(["source_shard", "original_captured_stage"])
        .requires("conversion_plan")
        .multiple(false)))]
    #[command(group(clap::ArgGroup::new("conversion_plan")
        .args(["plan", "calibrated_plan", "owner_plan"])
        .multiple(false)
        .conflicts_with_all(["input", "bpw", "scale_group", "sensitivity", "fisher",
            "format", "ladder", "planes", "group", "grid", "rotate"])))]
    Quantize {
        /// Path to the fp16/bf16/f32 `.safetensors` source model.
        #[arg(long, alias = "model", required_unless_present = "conversion_plan")]
        input: Option<PathBuf>,
        /// Explicit typed-plan receiver shared with convert; no legacy recipe remapping.
        #[command(flatten)]
        plan: Box<convert_plan::PlanArgs>,
        /// Legacy SALT bundle file, or a new model.trit/evidence.jsonl directory with a plan.
        #[arg(long, alias = "out")]
        output: PathBuf,
        /// Target average bits-per-weight (`1.585` = all base ternary … `~4.75` at T=3).
        /// Applies to `--ladder itf` only (default 2.0 there); the geometric
        /// ladder derives its rate from `--planes` and REJECTS this flag.
        #[arg(long)]
        bpw: Option<f64>,
        /// Base-plane scale granularity: `block` (per-256-block) or `tensor` (per-tensor,
        /// for a BitNet b1.58 master). `--ladder itf` only (default `block`).
        #[arg(long, value_enum)]
        scale_group: Option<quantize::ScaleGroupArg>,
        /// Plane-allocation sensitivity: `uniform` (allocate purely by reconstruction-error
        /// reduction) or `energy` (weight `‖w‖²` proxy — spend planes on high-energy groups).
        #[arg(long, value_enum, default_value_t = SaltSensitivityArg::Uniform)]
        sensitivity: SaltSensitivityArg,
        /// Optional diagonal-Fisher sensitivity sidecar: a `.safetensors` file mapping each
        /// weight-tensor name to its per-weight Fisher `E[(∂L/∂w)²]` (same shape as the weight).
        /// When set it OVERRIDES `--sensitivity`, allocating planes by loss curvature per tile
        /// (plan 0039) — spend bits where the loss is sensitive, not merely where magnitude is.
        #[arg(long)]
        fisher: Option<PathBuf>,
        /// Output container: `sidecar` (single-file `.tslb` bundle) or `gguf`
        /// (GGUF container holding the SALT rows).
        #[arg(long, value_enum, default_value_t = quantize::OutputFormat::Sidecar)]
        format: quantize::OutputFormat,
        /// Fitter. `geometric` (default) is the balanced-ternary ladder: one anchor per group,
        /// `s_p = s0*3^-(p-1)`. `itf` is the previous free-scale fit, kept for reproducing
        /// published numbers and because it beats the ladder below 3 planes.
        #[arg(long, value_enum, default_value_t = quantize_ladder::LadderArg::Geometric)]
        ladder: quantize_ladder::LadderArg,
        /// Plane count for `--ladder geometric`. 4 measures 1.024x fp on SmolLM2-360M in the
        /// configuration this command can write (no calibration fold, no rotation); 3 measures
        /// 1.335x. Below 3 the ladder is refused — see the error text.
        #[arg(long, default_value_t = 4)]
        planes: usize,
        /// Scale-group width for `--ladder geometric`. Must be a multiple of 256: a TQ2_0 block
        /// carries one f16 scale per 256 trits, so a smaller group would need two anchors in one
        /// block.
        #[arg(long, default_value_t = 256)]
        group: usize,
        /// Delta candidates per group for the ladder's `s0` grid search.
        #[arg(long, default_value_t = 16)]
        grid: usize,
        /// Fit `--ladder geometric` in the Hadamard-rotated basis and record it in the bundle.
        ///
        /// Off by default here, unlike `convert`, because this command's other two containers
        /// cannot carry the rotation: only `--format sidecar` writes a version-2 bundle, and
        /// passing this with a progressive bundle or a SALT GGUF is refused rather than written
        /// silently wrong.
        ///
        /// Worth taking when the container allows it. Measured on SmolLM2-135M, WikiText-2 full
        /// split, in the no-fold configuration this command ships: **1.167x fp with rotation
        /// against 1.246x without at T=3** — and rotation is what the ladder's rigid 1/3 spacing
        /// needs, which is why the unrotated `--planes 2` case is 323x fp and refused outright.
        #[arg(long)]
        rotate: bool,
    },
}

impl Command {
    fn evidence_name(&self) -> &'static str {
        match self {
            Self::Doctor => "doctor",
            #[cfg(target_os = "linux")]
            Self::Ps => "ps",
            #[cfg(target_os = "linux")]
            Self::Stop { .. } => "stop",
            Self::Add { .. } => "add",
            Self::List => "list",
            Self::Remove { .. } => "remove",
            Self::Show { .. } => "show",
            Self::Verify { .. } => "verify",
            Self::Run { .. } => "run",
            Self::Chat { .. } => "chat",
            Self::Serve { .. } => "serve",
            Self::Inspect { .. } => "inspect",
            Self::Qtea { .. } => "qtea",
            Self::InspectTrit { .. } => "inspect-trit",
            Self::Migrate { .. } => "migrate",
            Self::ListBackends => "list-backends",
            Self::Campaign { .. } => "campaign",
            Self::Salt { .. } => "salt",
            Self::Pull { .. } => "pull",
            Self::Generate { .. } => "generate",
            Self::Report { report } => match report {
                ReportCommand::Sparsity { .. } => "report.sparsity",
                ReportCommand::Decode { .. } => "report.decode",
                ReportCommand::Compare { .. } => "report.compare",
                ReportCommand::Ttft { .. } => "report.ttft",
                ReportCommand::Parity { .. } => "report.parity",
                ReportCommand::Salt { .. } => "report.salt",
                ReportCommand::SaltModel { .. } => "report.salt-model",
            },
            Self::Release { .. } => "release",
            Self::Evidence { .. } => "evidence",
            Self::Repack { .. } => "repack",
            Self::Transport { .. } => "transport",
            Self::Convert { .. } => "convert",
            Self::Quantize { .. } => "quantize",
        }
    }
}

/// Benchmark/validation reports.
#[derive(Subcommand, Debug)]
enum ReportCommand {
    /// Ternary weight sparsity census: element-zero %, all-zero-block %,
    /// entropy bits/weight and projected traffic savings per tensor (Track A
    /// ground truth — run per model, per checkpoint).
    Sparsity {
        /// Path to the `.gguf` model file (I2_S / Q2_0 / TQ1_0 / TQ2_0 tensors).
        #[arg(long, alias = "input")]
        model: PathBuf,
    },
    /// Decode-only throughput after prefill.
    Decode {
        /// Path to the `.gguf` model file.
        #[arg(long, alias = "input")]
        model: PathBuf,
        /// Path to a JSON file holding the input token IDs.
        #[arg(long)]
        tokens: PathBuf,
        /// Backend name from the runtime registry.
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Timed single-token decode steps.
        #[arg(long, default_value_t = 8)]
        decode_steps: usize,
        /// Untimed decode warmup steps after prefill.
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ReportFormat::Both)]
        format: ReportFormat,
    },
    /// Time to first token / prefill latency.
    Ttft {
        /// Path to the `.gguf` model file.
        #[arg(long, alias = "input")]
        model: PathBuf,
        /// Path to a JSON file holding the input token IDs.
        #[arg(long)]
        tokens: PathBuf,
        /// Backend name from the runtime registry.
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Number of full prefill runs.
        #[arg(long, default_value_t = 1)]
        runs: usize,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ReportFormat::Both)]
        format: ReportFormat,
    },
    /// One-command benchmark bundle for the public ledger (ADR 0026 Track R):
    /// decode ×N (order-stable) + prefill/ttft, plus environment capture
    /// (GPU, driver, VRAM co-residency) — the JSON that docs/BENCHMARKS.md
    /// numbers must reproduce from.
    Compare {
        /// Path to the `.gguf` model file.
        #[arg(long, alias = "input")]
        model: PathBuf,
        /// Path to a JSON file holding the input token IDs.
        #[arg(long)]
        tokens: PathBuf,
        /// Backend name from the runtime registry.
        #[arg(long, default_value = "cuda")]
        backend: String,
        /// Cycle/truncate the token file to exactly this prompt length
        /// (512 = the pp512 ledger shape). 0 = use the file as-is.
        #[arg(long, default_value_t = 512)]
        prompt_len: usize,
        /// Timed decode steps per decode repetition.
        #[arg(long, default_value_t = 256)]
        decode_steps: usize,
        /// Untimed decode warmup steps after prefill.
        #[arg(long, default_value_t = 16)]
        warmup: usize,
        /// Decode repetitions (median reported).
        #[arg(long, default_value_t = 3)]
        reps: usize,
        /// Prefill runs for the ttft p50.
        #[arg(long, default_value_t = 5)]
        runs: usize,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ReportFormat::Both)]
        format: ReportFormat,
    },
    /// CPU-vs-CUDA greedy parity.
    Parity {
        /// Path to the `.gguf` model file.
        #[arg(long, alias = "input")]
        model: PathBuf,
        /// Path to a JSON file holding the input token IDs.
        #[arg(long)]
        tokens: PathBuf,
        /// Maximum generated tokens to compare.
        #[arg(long, default_value_t = 16)]
        max_new: usize,
        /// End-of-sequence token ID.
        #[arg(long, default_value_t = DEFAULT_EOS)]
        eos: u32,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ReportFormat::Both)]
        format: ReportFormat,
    },
    /// SALT bpw/error report for a flat JSON fp32 matrix.
    Salt {
        /// Path to a JSON array of row-major fp32 weights.
        #[arg(long, alias = "model")]
        input: PathBuf,
        /// Number of matrix rows.
        #[arg(long)]
        rows: usize,
        /// Input features per row.
        #[arg(long)]
        k: usize,
        /// Comma-separated bpw budgets, e.g. `1.585,2.0,2.5`.
        #[arg(long)]
        budgets: String,
        /// Sensitivity proxy.
        #[arg(long, value_enum, default_value_t = SaltSensitivityArg::Uniform)]
        sensitivity: SaltSensitivityArg,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ReportFormat::Both)]
        format: ReportFormat,
    },
    /// SALT reconstruction-fidelity over a real fp safetensors master: quantize every
    /// 2D weight at each bpw budget and report whole-model (± per-tensor) error
    /// (Uniform vs sensitivity-allocated). Needs the fp master, not a quantized model.
    SaltModel {
        /// Path to the fp (bf16/f16/f32) safetensors master.
        #[arg(long, alias = "model")]
        input: PathBuf,
        /// Comma-separated bpw budgets, e.g. `1.585,2.0,2.5,3.0`.
        #[arg(long)]
        budgets: String,
        /// Sensitivity proxy for plane allocation.
        #[arg(long, value_enum, default_value_t = SaltSensitivityArg::Uniform)]
        sensitivity: SaltSensitivityArg,
        /// Base-plane scale granularity.
        #[arg(long, value_enum, default_value_t = quantize::ScaleGroupArg::Block)]
        scale_group: quantize::ScaleGroupArg,
        /// Only quantize the first N 2D tensors (0 = all) — a quick smoke on huge models.
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Include the per-tensor breakdown in the report.
        #[arg(long, default_value_t = false)]
        per_tensor: bool,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ReportFormat::Both)]
        format: ReportFormat,
    },
}

/// Report output format.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum ReportFormat {
    /// Human-readable table plus JSON.
    Both,
    /// JSON only.
    Json,
    /// Human-readable table only.
    Table,
}

/// SALT report sensitivity proxy.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum SaltSensitivityArg {
    /// Uniform group weighting.
    Uniform,
    /// Weight-energy proxy.
    Energy,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let command_name = cli.command.evidence_name();
    let evidence =
        evidence::EvidenceSession::start(cli.evidence, cli.evidence_out, cli.run_id, command_name)?;
    let command_result = (|| -> anyhow::Result<()> {
        match cli.command {
            Command::Doctor => local::doctor(),
            #[cfg(target_os = "linux")]
            Command::Ps => {
                for instance in tritium_ai::managed::instances()? {
                    println!("{instance}")
                }
            }
            #[cfg(target_os = "linux")]
            Command::Stop { name } => tritium_ai::managed::stop(&name)?,
            Command::Add { name, location } => location.open()?.register(&name)?,
            Command::Remove { name } => tritium_ai::remove(&name)?,
            Command::List => {
                for name in tritium_ai::list_models()? {
                    println!("{name}")
                }
            }
            Command::Show { location } => {
                println!("{}", serde_json::to_string_pretty(location.open()?.info())?)
            }
            Command::Verify { location, expected } => {
                println!("{}", location.open()?.verify(expected.as_deref())?)
            }
            Command::Run {
                options,
                prompt,
                json,
            } => local::run(options, prompt, json, false)?,
            Command::Chat { options } => local::run(options, None, false, true)?,
            Command::Serve {
                options,
                port,
                detach,
                keep_alive,
            } => local::serve(options, port, detach, keep_alive.as_deref())?,
            Command::Inspect { path } => inspect::run(&path)?,
            Command::Qtea { qtea } => qtea_campaign::run(qtea)?,
            Command::InspectTrit { args } => inspect_trit::run(*args)?,
            Command::Migrate { migrate: command } => migrate::run(command)?,
            Command::ListBackends => backends::run(),
            Command::Campaign { campaign: command } => campaign::run(command)?,
            Command::Salt { salt: command } => salt::run(command)?,
            Command::Pull {
                repo,
                file,
                revision,
            } => pull::run(&repo, file.as_deref(), &revision)?,
            Command::Generate {
                model,
                typed,
                qtea,
                backend,
                joined,
                tokens,
                prompt,
                max_new,
                greedy,
                eos,
            } => {
                if let Some(path) = qtea {
                    generate::run_qtea(
                        &path,
                        backend.as_deref().unwrap_or("cpu"),
                        tokens.as_deref(),
                        prompt.as_deref(),
                        max_new,
                        greedy,
                        eos.context("QTEA generation requires --eos")?,
                    )?;
                } else if let Some(path) = typed {
                    generate::run_typed(
                        &path,
                        backend.as_deref().unwrap_or("cpu"),
                        tokens.as_deref(),
                        prompt.as_deref(),
                        max_new,
                        greedy,
                        eos.context("typed generation requires --eos")?,
                    )?;
                } else {
                    // Compatibility token-file behavior is intentionally unchanged.
                    let ids = tokens.map(|p| generate::read_token_file(&p)).transpose()?;
                    let source = match (&ids, &prompt) {
                        (Some(ids), _) => generate::Prompt::Ids(ids),
                        (None, Some(text)) => generate::Prompt::Text(text),
                        (None, None) => unreachable!("clap requires --tokens or --prompt"),
                    };
                    if joined.enabled() {
                        generate::run_joined(
                            model
                                .as_deref()
                                .context("joined generation requires --model")?,
                            &joined,
                            &source,
                            max_new,
                            greedy,
                            eos.context("joined generation requires --eos")?,
                        )?;
                    } else {
                        generate::run(
                            model.as_deref().context("generation requires --model")?,
                            &source,
                            max_new,
                            greedy,
                            eos.unwrap_or(DEFAULT_EOS),
                        )?;
                    }
                }
            }
            Command::Repack { input, output, to } => repack::run(&input, &output, to)?,
            Command::Transport { transport: command } => transport::run(command)?,
            Command::Release { release: command } => release::run(command)?,
            Command::Evidence { evidence: command } => evidence::run(command)?,
            Command::Report { report: command } => match command {
                ReportCommand::Sparsity { model } => report::sparsity(&model)?,
                ReportCommand::Decode {
                    model,
                    tokens,
                    backend,
                    decode_steps,
                    warmup,
                    format,
                } => {
                    let ids = generate::read_token_file(&tokens)?;
                    report::decode(&model, &ids, &backend, decode_steps, warmup, format)?;
                }
                ReportCommand::Compare {
                    model,
                    tokens,
                    backend,
                    prompt_len,
                    decode_steps,
                    warmup,
                    reps,
                    runs,
                    format,
                } => {
                    let ids = generate::read_token_file(&tokens)?;
                    report::compare(
                        &model,
                        &ids,
                        &backend,
                        prompt_len,
                        decode_steps,
                        warmup,
                        reps,
                        runs,
                        format,
                    )?
                }
                ReportCommand::Ttft {
                    model,
                    tokens,
                    backend,
                    runs,
                    format,
                } => {
                    let ids = generate::read_token_file(&tokens)?;
                    report::ttft(&model, &ids, &backend, runs, format)?;
                }
                ReportCommand::Parity {
                    model,
                    tokens,
                    max_new,
                    eos,
                    format,
                } => {
                    let ids = generate::read_token_file(&tokens)?;
                    report::parity(&model, &ids, max_new, eos, format)?;
                }
                ReportCommand::Salt {
                    input,
                    rows,
                    k,
                    budgets,
                    sensitivity,
                    format,
                } => report::salt(&input, rows, k, &budgets, sensitivity, format)?,
                ReportCommand::SaltModel {
                    input,
                    budgets,
                    sensitivity,
                    scale_group,
                    limit,
                    per_tensor,
                    format,
                } => report::salt_model(
                    &input,
                    &budgets,
                    sensitivity,
                    scale_group,
                    limit,
                    per_tensor,
                    format,
                )?,
            },
            Command::Convert {
                model,
                plan,
                out,
                calib,
                calib_tokens,
                fold_alpha,
                no_rotation,
                activation_aware,
                gptq_decay,
                gptq_scale_refit,
                gptq_decay_ramp,
                dense_container,
                planes,
                group,
                grid,
            } => {
                if plan.enabled() {
                    convert_plan::run(&plan, &out)?;
                } else {
                    convert::run(
                        model.as_deref().expect("clap requires legacy --model"),
                        &out,
                        &convert::ConvertConfig {
                            calib,
                            calib_tokens,
                            fold_alpha,
                            ladder: quantize_ladder::LadderConfig {
                                planes,
                                group,
                                grid,
                                rotate: !no_rotation,
                            },
                            dense_container,
                            activation_aware,
                            gptq_decay: gptq_decay.0,
                            gptq_scale_refit: match gptq_scale_refit {
                                ScaleRefitArg::PostPass => {
                                    tritium_nn::salt_fit::ScaleRefitMode::PostPass
                                }
                                ScaleRefitArg::InLoop => {
                                    tritium_nn::salt_fit::ScaleRefitMode::InLoop
                                }
                            },
                            gptq_decay_ramp,
                        },
                    )?;
                }
            }
            Command::Quantize {
                input,
                plan,
                output,
                bpw,
                scale_group,
                sensitivity,
                fisher,
                format,
                ladder,
                planes,
                group,
                grid,
                rotate,
            } => {
                if plan.enabled() {
                    convert_plan::run(&plan, &output)?;
                } else {
                    quantize::run(
                        input
                            .as_deref()
                            .context("legacy quantize requires --input")?,
                        &output,
                        bpw,
                        scale_group,
                        sensitivity,
                        fisher.as_deref(),
                        format,
                        ladder,
                        quantize_ladder::LadderConfig {
                            planes,
                            group,
                            grid,
                            // Opt-in here: two legacy containers cannot record rotation.
                            // The existing quantizer refuses those combinations.
                            rotate,
                        },
                    )?;
                }
            }
        }
        Ok(())
    })();
    let evidence_result = evidence.finish(command_name, command_result.is_ok());
    match (command_result, evidence_result) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(command_error), Ok(())) => Err(command_error),
        (Ok(()), Err(evidence_error)) => Err(evidence_error),
        (Err(command_error), Err(evidence_error)) => Err(anyhow::anyhow!(
            "command failed ({command_error}); evidence recording also failed ({evidence_error})"
        )),
    }
}

/// `--gptq-decay`: `None` is `auto` (per tensor from the calibration size), else a value in (0, 1].
///
/// A newtype rather than a bare `Option<f64>`: clap reads an `Option<T>` field as "optional
/// argument of type `T`", so a parser that itself returns `Option<f64>` mismatches at runtime.
#[derive(Clone, Copy, Debug)]
struct DecayArg(Option<f64>);

fn parse_decay(value: &str) -> Result<DecayArg, String> {
    if value.eq_ignore_ascii_case("auto") {
        return Ok(DecayArg(None));
    }
    let decay: f64 = value
        .parse()
        .map_err(|_| format!("expected `auto` or a number in (0, 1], got `{value}`"))?;
    if decay > 0.0 && decay <= 1.0 {
        Ok(DecayArg(Some(decay)))
    } else {
        Err(format!(
            "expected `auto` or a number in (0, 1], got `{value}`"
        ))
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum ScaleRefitArg {
    #[default]
    PostPass,
    InLoop,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_convert_requires_bindings_and_refuses_every_legacy_override() {
        let base = [
            "tritium",
            "convert",
            "--plan",
            "plan.json",
            "--source-shard",
            "weights.safetensors",
            "--conversion-run-id",
            "stable",
            "--out",
            "out",
        ];
        let cli = Cli::try_parse_from(base).expect("typed convert");
        assert!(
            matches!(cli.command, Command::Convert { model: None, plan, .. } if plan.enabled())
        );
        for extra in [
            vec!["--model", "model"],
            vec!["--calib", "corpus"],
            vec!["--calib-tokens", "4096"],
            vec!["--fold-alpha", "0.75"],
            vec!["--no-rotation"],
            vec!["--activation-aware"],
            vec!["--gptq-decay", "auto"],
            vec!["--gptq-scale-refit", "post-pass"],
            vec!["--gptq-decay-ramp"],
            vec!["--dense-container"],
            vec!["--planes", "4"],
            vec!["--group", "256"],
            vec!["--grid", "16"],
            vec!["--calibrated-plan", "cal.json"],
            vec!["--calibration-cache", "weight=cache.trit"],
        ] {
            assert!(
                Cli::try_parse_from(base.into_iter().chain(extra.iter().copied())).is_err(),
                "typed plan accepted forbidden legacy arguments: {extra:?}"
            );
        }
        for missing in ["--source-shard", "--conversion-run-id"] {
            let mut args = base.to_vec();
            let i = args.iter().position(|a| *a == missing).unwrap();
            args.drain(i..i + 2);
            assert!(Cli::try_parse_from(args).is_err());
        }
        for extra in [
            vec!["--asset", "config.json=config.json"],
            vec!["--max-plan-bytes", "10"],
            vec!["--input-gram", "weight=gram.bin"],
        ] {
            assert!(
                Cli::try_parse_from(
                    ["tritium", "convert", "--model", "model", "--out", "out"]
                        .into_iter()
                        .chain(extra)
                )
                .is_err()
            );
        }
    }

    #[test]
    fn typed_quantize_reuses_plan_contract_and_rejects_legacy_overrides() {
        let base = [
            "tritium",
            "quantize",
            "--plan",
            "plan.json",
            "--source-shard",
            "weights.safetensors",
            "--conversion-run-id",
            "stable",
            "--output",
            "out",
        ];
        let cli = Cli::try_parse_from(base).expect("typed quantize");
        assert!(
            matches!(cli.command, Command::Quantize { input: None, plan, .. } if plan.enabled())
        );
        for extra in [
            vec!["--input", "weights"],
            vec!["--model", "weights"],
            vec!["--bpw", "2"],
            vec!["--scale-group", "block"],
            vec!["--sensitivity", "uniform"],
            vec!["--fisher", "fisher"],
            vec!["--format", "sidecar"],
            vec!["--ladder", "geometric"],
            vec!["--planes", "4"],
            vec!["--group", "256"],
            vec!["--grid", "16"],
            vec!["--rotate"],
            vec!["--calibrated-plan", "cal.json"],
            vec!["--calibration-cache", "weight=cache.trit"],
        ] {
            assert!(
                Cli::try_parse_from(base.into_iter().chain(extra.iter().copied())).is_err(),
                "typed quantize accepted legacy/mixed flag: {extra:?}"
            );
        }
        for missing in [
            "--plan",
            "--source-shard",
            "--conversion-run-id",
            "--output",
        ] {
            let mut args = base.to_vec();
            let i = args.iter().position(|a| *a == missing).unwrap();
            args.drain(i..i + 2);
            assert!(Cli::try_parse_from(args).is_err(), "missing {missing}");
        }
        let legacy = [
            "tritium", "quantize", "--input", "weights", "--output", "bundle",
        ];
        assert!(matches!(Cli::try_parse_from(legacy).unwrap().command,
            Command::Quantize { input: Some(_), plan, .. } if !plan.enabled()));
        for extra in [
            vec!["--asset", "config.json=config.json"],
            vec!["--max-plan-bytes", "10"],
            vec!["--input-gram", "weight=gram"],
            vec!["--calibration-cache", "weight=cache"],
            vec!["--conversion-run-id", "stable"],
            vec!["--source-shard", "weights"],
            vec!["--max-evidence-bytes", "10"],
        ] {
            assert!(Cli::try_parse_from(legacy.into_iter().chain(extra.iter().copied())).is_err());
        }
    }

    #[test]
    fn convert_cli_accepts_explicit_gptq_scale_refit_mode() {
        let cli = Cli::try_parse_from([
            "tritium",
            "convert",
            "--model",
            "model",
            "--out",
            "out",
            "--activation-aware",
            "--calib",
            "tokens.json",
            "--gptq-scale-refit",
            "in-loop",
            "--gptq-decay",
            "0.5",
            "--evidence",
            "det",
            "--run-id",
            "convert-merge-probe",
        ])
        .expect("convert CLI with in-loop scale refit");
        assert_eq!(cli.evidence, evidence::EvidenceMode::Det);
        assert_eq!(cli.run_id.as_deref(), Some("convert-merge-probe"));
        assert!(matches!(
            cli.command,
            Command::Convert {
                gptq_scale_refit: ScaleRefitArg::InLoop,
                gptq_decay: DecayArg(Some(decay)),
                ..
            } if decay.to_bits() == 0.5_f64.to_bits()
        ));
    }

    #[test]
    fn campaign_teacher_cache_cli_parses_fixed_window_inputs() {
        let cli = Cli::try_parse_from([
            "tritium",
            "campaign",
            "teacher-cache",
            "--model-dir",
            "model",
            "--corpus",
            "tokens.json",
            "--seq-len",
            "32",
            "--output",
            "teacher.ttpr",
        ])
        .expect("teacher-cache CLI");

        assert!(matches!(
            cli.command,
            Command::Campaign {
                campaign: campaign::CampaignCommand::TeacherCache { seq_len: 32, .. }
            }
        ));
    }

    #[test]
    fn campaign_run_cli_parses_config() {
        let cli = Cli::try_parse_from(["tritium", "campaign", "run", "--config", "campaign.json"])
            .expect("campaign run CLI");

        assert!(matches!(
            cli.command,
            Command::Campaign {
                campaign: campaign::CampaignCommand::Run { config }
            } if config == std::path::Path::new("campaign.json")
        ));
    }

    #[test]
    fn evidence_flags_are_global_and_deterministic_mode_accepts_run_id() {
        let cli = Cli::try_parse_from([
            "tritium",
            "list-backends",
            "--evidence",
            "det",
            "--run-id",
            "stable-run",
        ])
        .expect("global evidence flags after the command");
        assert_eq!(cli.evidence, evidence::EvidenceMode::Det);
        assert_eq!(cli.run_id.as_deref(), Some("stable-run"));
    }

    #[test]
    fn qwen36_preflight_cli_parses_immutable_candidate_output() {
        let cli = Cli::try_parse_from([
            "tritium",
            "salt",
            "qwen36-preflight",
            "--model-dir",
            "model",
            "--work-root",
            "work",
            "--output",
            "candidate.json",
        ])
        .expect("Qwen3.6 preflight CLI");

        assert!(matches!(
            cli.command,
            Command::Salt {
                salt: salt::SaltCommand::Qwen36Preflight {
                    model_dir,
                    work_root,
                    output,
                }
            } if model_dir == std::path::Path::new("model")
                && work_root == std::path::Path::new("work")
                && output == std::path::Path::new("candidate.json")
        ));
    }
}
