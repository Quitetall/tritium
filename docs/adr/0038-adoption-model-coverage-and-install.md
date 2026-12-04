# ADR 0038 — Adoption: model coverage, one-shot conversion, and installability

Status: **PROPOSED** (2026-08-08)

- **Deciders:** Brian Lam
- **Relates:** ships the geometric-ladder fitter of the WS-0/WS-1/WS-2 parity work into a
  user-facing command; consumes the release machinery of
  [ADR 0033](./0033-v11-full-public-release.md); the receipt/ancestry model is the one
  [ADR 0028](./0028-salt-v2-additive-ternarization.md) defines; publishing artifacts (WS-8)
  interacts with the audited model ladder in the README release claims.
- **User decisions bound (2026-08-08):** (1) install ships in **both tiers, staged** —
  documented `cargo install` first, prebuilt binaries + shell installer second; (2) model
  coverage is **eventually full**, sequenced as *shared wins first, specific wins when they
  matter*; (3) **import before export** — let others bring models in now, publish our own
  artifacts once flagship results land; (4) wiring the geometric ladder into the CLI is
  **in scope here**, as the precondition.

> **Claim boundary.** This ADR records a plumbing decision and an implementation sequence.
> It asserts no new research result. The quality figures it cites as *targets* were measured
> in the test harnesses on 2026-08-08 and are reproduced here only as acceptance gates.

## Context

Tritium is a quantization research platform with an inference engine attached. Someone who
wants to run an LLM is better served by Ollama or llama.cpp today; someone who wants to
*make and audit* a ternary model has no real alternative. The gap between those two
sentences is not research — it is four pieces of missing plumbing, all found by reading the
tree:

1. **The good quantizer is not shipped.** `tritium quantize`
   (`crates/tritium-cli/src/quantize.rs`) drives the old `--bpw`/`--sensitivity`
   plane-allocation path. `grep -n geometric` across the CLI and `tritium-quantize` returns
   nothing. The measured PTQ results — T=3 → **1.034× fp**, T=4 → **1.009× fp** — exist only
   in `crates/tritium-train/src/ops/ste.rs` and the test harnesses. **No user-facing command
   can produce them.**
2. **No way to acquire a convertible model.** `crates/tritium-cli/src/pull.rs` filters to
   `.gguf` and hard-errors otherwise. Conversion input is fp16/bf16 safetensors, so getting
   one is entirely manual.
3. **No end-to-end command, and no text.** `tritium generate` takes `--model <.gguf>` plus
   `--tokens <json array of ints>` — there is no prompt path, though
   `crates/tritium-cli/Cargo.toml:73` already depends on `tokenizers`. Bundle loading with
   tokenizer assets exists only as `Qwen35SaltV2LanguageMtpModel::load_bundle_profile`, which
   is architecture-specific.
4. **No install story.** README documents `cargo build` from source and has no Install
   section. Both binaries exist (`tritium`, `tritium-serve`) and `1.1.0-rc.0` is on
   crates.io, so Tier 1 is close but undocumented and untested.

**Intended outcome:** `install → convert a model off HF → run it with a text prompt`, in
three commands, producing a bundle at the quality the repo can actually reach.

## Decision

Ship the adoption spine in the sequence below. WS-1 gates everything: without it the product
of "grab a model and ternarize it" is the *old* fitter's 1.40× at T=3, not 1.034×, and every
later workstream would deliver a worse model than the repo can already build.

---

## WS-1 — Ship the geometric ladder in the CLI (precondition)

- Add a ladder path to `crates/tritium-quantize/` that **calls the existing, already-gated
  fitter** — do not reimplement: `ste::salt_quantize_forward_grouped_geometric`,
  `ste::geometric_ladder_fit`, `ste::ternary_bits_per_weight_geometric`
  (`crates/tritium-train/src/ops/ste.rs`).
- Extend `tritium quantize` with `--ladder geometric|itf` (**default `geometric`**),
  `--planes N` (1..=9), `--grid N` (default 16), `--rotate always|auto|never` (default
  `always`), `--group N` (default 128), `--fold-alpha` (default 0.75).
- Keep the legacy path reachable via `--ladder itf` so every published number stays
  reproducible. `--bpw` keeps working: map to the nearest plane count (B3 spacing is exactly
  **1.625 bpw/plane**) and print the resolved `--planes`.
- Promote the calibration/fold helpers out of the test tree
  (`crates/tritium-nn/tests/common/mod.rs`: `Calib`, `calibrate`, `fold`) into
  `tritium-quantize`, and have the tests import them from there. **The CLI and the harness
  must share one implementation** — a second copy is exactly the train/eval quantizer
  mismatch that already forced a retraction in this repo.
- **Gate:** a CLI-produced quantization at `g128 grid16 rotate=always fold 0.75 planes=3`
  reproduces the harness's SmolLM2-135M number (**23.441 ppl / 1.034× fp**, WikiText-2
  32,768-token held-out) and matches the harness tensors **bit-for-bit** at identical knobs.

## WS-2 — `tritium pull` fetches safetensors masters

- Drop the `.gguf`-only filter in `crates/tritium-cli/src/pull.rs`; add
  `--kind gguf|safetensors`, inferred by default from what the repo contains.
- Fetch the full conversion input set: `*.safetensors` (+ `model.safetensors.index.json` for
  sharded repos), `config.json`, `tokenizer.json`, `tokenizer_config.json`.
- Reuse the sharded/streaming reader in `crates/tritium-format/src/safetensors.rs`. Keep the
  existing resume + atomic-rename behaviour.
- Fail early and clearly on an unsupported `model_type`, naming the architectures that do
  work (the loader covers `llama`, `qwen2`, `qwen3`).

## WS-3 — `tritium convert`: one command, HF repo → runnable bundle

- New subcommand `tritium convert <hf-repo|local-dir> --planes 3 -o <bundle-dir>`, composing
  pull (WS-2) → `ModelRunner::from_hf`/`load_hf` → calibrate → fold → ladder fit (WS-1) →
  write bundle.
- Bundle contents: packed SALT weights, `tokenizer.json`, `tokenizer_config.json`, manifest,
  and a **fidelity receipt** (bpw, planes, group, rotation, fold α, per-tensor reconstruction
  error, source repo + revision + digest). The receipt is the repo's actual differentiator —
  emit it by default, not behind a flag.
- Generalize bundle load/save off `Qwen35SaltV2LanguageMtpModel::load_bundle_profile`
  (`crates/tritium-nn/src/model/qwen35_salt_v2.rs`) into an architecture-agnostic loader,
  keeping the Qwen3.5 flagship profile as one implementation of it.
- Print the resolved recipe and receipt summary on completion.

### Implementation notes — what the fold forced (2026-08-25)

**The output has to be a directory, and it was never optional.** `ModelWeights::load_salt`
(`crates/tritium-nn/src/model/hf.rs:161`) states it outright: *"only 1D norms come from the fp
master."* The bundle carries the 2-D matrices and the token table; the norms are read from
safetensors in `model_dir`. The salience fold modifies **both** — columns scaled by `s`, the
preceding norm divided by `s`. So a converter that emitted only a `.tslb` beside the source model
would produce an artifact that loads cleanly and evaluates as a **wrecked model**: weights carrying
a fold whose other half is missing. `convert` therefore writes `config.json` + a norms-only
`model.safetensors` (244 KiB at 360M) + `model.tslb` + tokenizer assets.

This is the same asymmetry that makes the **Hadamard rotation unrepresentable** — a rotated fit
reconstructs `W·H` and the format has nowhere to record `H`. The fold escapes it *only* because its
other half lands in a tensor the format already carries. Rotation stays off; the receipt records
`"rotation": "none"` explicitly so its absence is evidence rather than an omission.

**Naming is a shared-source-of-truth problem.** The bundle must label each matrix with the name the
loader resolves. `NameSchema` was `pub(crate)` with `pub(super)` methods, so the CLI could not reach
it — and hardcoding the HF spellings in a second crate is how a rename becomes an artifact that
writes fine and resolves nothing. Resolved by widening `NameSchema` to crate visibility and adding
`tritium_nn::calibrate::{weight_names, norm_tensors}` next to `extract`, so one spelling serves both
the loader and every writer.

**`convert` reloads its own output before reporting success.** Every failure mode here — a name the
loader does not look up, a shape the bundle disagrees with, a norm under the wrong key — yields a
*structurally valid* file that simply never resolves. Nothing short of a reload distinguishes that
from a good run.

**Still open after WS-3:** nothing in the CLI consumes a converted directory. `generate` is
GGUF-only and `report` takes fp masters, so the artifact is library-loadable
(`ModelRunner::from_salt`) and CLI-unrunnable. That is WS-4, and it is now the binding constraint on
the adoption spine, not a nicety.

## WS-4 — Make the output runnable with text

- `tritium generate --model <bundle-dir|.gguf> --prompt "..."`, keeping `--tokens` for the
  raw path. Enable the existing `tokenizer` feature (`crates/tritium-nn/Cargo.toml:60`).
- `tritium-serve --bundle <dir>` accepts the generic bundle, not just the flagship profile.
- `docs/book/src/quickstart.md` becomes exactly three commands.

### Implementation notes (2026-08-26)

`generate` now dispatches on **content**, not on the `--model` spelling: a directory holding
`model.tslb` is a `convert` output and loads through `ModelRunner::from_salt`; anything else is read
as GGUF. A mistyped path then fails as "not a model" instead of being silently treated as the other
kind, and a directory without a bundle names what is missing.

`--tokens` and `--prompt` are mutually exclusive because they are different *contracts*, not two
spellings of one: `--tokens` promises exact ids in, exact ids out with no tokenizer in the loop, and
stays the reproducible path. `--prompt` uses the **model's own** tokenizer — `tokenizer.json` from a
converted directory, or the BPE embedded in a GGUF. There is deliberately no fallback tokenizer:
ids are only meaningful relative to the vocabulary that produced them, so a default would silently
calibrate or generate against gibberish. Decoded text is printed only when text went in.

`tritium-serve --bundle` and the quickstart rewrite are still open.

## WS-4b — Report the activation precision (NEW, and it is load-bearing)

Found while gating WS-3: **every SALT perplexity this repo has published is W-ternary / A-fp32.**
The research harnesses score `ste::salt_quantize_forward_grouped*` dense reconstructions through
`Tape::dense_matmul`, which consumes fp32 activations. The shipping runtime does not —
`SaltLinear::forward` (`crates/tritium-nn/src/layers/salt.rs:114`) calls `quantize_activation_int8`
before every projection, and `Projection::Salt` declares `ProjectionActivationMode::A8` where
`Projection::Dense` declares `F32`.

Measured on SmolLM2-360M at T=4/g256, after ruling out the evaluator (fp scores **18.240 through
both** the tape and `ModelRunner`) and the packer (bytes decode to the fit at 0.000271, the f16
floor, across all 225 real tensors): the artifact costs **1.0276x** more than its own fit.

So the fp-parity claim is a *weight-quantization* result — true, but not what a user measures after
`convert`. Consequences:

Measured across plane count (`a8_activation_cost`; T=4 reproduced the diagnostic **exactly**,
18.746 / 19.263, from a separately-written harness):

| T | weights-only | deployed | tax on ppl | **excess over fp** |
|---|---|---|---|---|
| 3 | 1.3440x | 1.3889x | +3.33% | 34.40% → 38.89% (**1.13x**) |
| 4 | 1.0277x | 1.0560x | +2.76% | 2.77% → **5.60%** (**2.02x**) |

**The tax column is the misleading one.** ~3% of perplexity at both plane counts reads like a
constant additive cost. As a fraction of the *excess over fp* — what a parity claim actually asserts
— int8 activations **double** the gap at T=4 and add 13% at T=3. A8 costs a *good* weight quantizer
more than a mediocre one, because there is less weight error left for it to hide behind.

- Any published parity number must state activation precision, or measure A8 alongside it. At T=4,
  quoting weights-only overstates the headline by **2x in excess terms**.
- The `convert` fidelity receipt is weight-space and cannot see this at all.
- A ladder-vs-integer comparison is only fair with activation precision held equal on both arms.
- **Roadmap consequence:** at T=4, recovering the A8 loss beats adding a fifth plane. The plane buys
  a fraction of the remaining 2.77% weight excess; finer-grained activation scales (per-group rather
  than per-row absmax) target 2.83 points taken in full today. Highest-leverage untested lever.

## WS-5 — Install Tier 1: documented `cargo install`

- README **Install** section: `cargo install tritium-cli --version 1.1.0-rc.0`. The
  `--version` is **mandatory** for a prerelease — say so explicitly; it is a known sharp edge
  from the launch-day publish.
- Document the feature matrix (default CPU; `--features cuda|metal|rocm|wgpu`) and each
  one's toolchain prerequisite.
- CI job installing from the registry into a clean container, running `tritium
  list-backends` plus a 135M convert+generate smoke — the documented command must be
  *tested*, not asserted.

## WS-6 — Install Tier 2: prebuilt binaries + shell installer

- CI cross-build matrix → GitHub Releases: linux-x86_64/aarch64, macos-arm64,
  windows-x86_64; CPU build plus a separate CUDA variant.
- `install.sh` with checksums and signature verification, detecting platform and installing
  `tritium` and `tritium-serve`; `curl -fsSL … | sh`.
- Reuse the release machinery already in `scripts/` (`assemble-release-candidate.py`,
  `oci-archive.py`, `generate-bundle-sbom.py`, `check-release-version.py`) rather than
  building a parallel pipeline.

## WS-7 — GGUF K-quant import (let others bring what they have)

- Add `Q4_K_M`, `Q5_K_M`, `Q6_K` dequant readers to `crates/tritium-format/src/gguf.rs`
  (today: `I2_S`, `Q2_0`, `Q8_0`, `TQ1_0`, `TQ2_0`).
- **Scoped honestly:** K-quant import exists for *running* those models and for
  fp-master-free experimentation. Feeding an already-lossy 4-bit source into ternarization
  compounds error, so `tritium convert` **warns loudly** when its input is a lossy quant and
  records that fact in the receipt. Prefer a safetensors master whenever one exists.

## WS-8 — Export flagship artifacts (gated: after results, not before)

- Publish SALT bundles + fidelity receipts under a Tritium HF org; teach `tritium pull` to
  fetch them, so a ready ternary model is one command.
- **Gate:** a model ships only with a reproduced held-out number on the standard corpus and
  complete receipt ancestry.
- **First credible candidate** (measured 2026-08-08, WikiText-2 32,768-token held-out,
  PTQ-only): ternary SmolLM2-360M @ T=3 — **226.5 MB, 16.154 ppl** versus fp16-135M at
  **269.0 MB, 22.675 ppl**: 15.8% smaller *and* 28.8% better.
- **Publish it with its boundary.** The matched-bytes pair one budget up **fails**:
  ternary-1.7B @ T=2 = 16.839 ppl @ 723.9 MB loses to fp16-360M = 14.909 @ 723.6 MB. The
  variable is **T, not scale** — T=3 costs ~8% quality, T=2 costs ~62%, and only the former
  is cheap enough for the extra parameters to pay. The claim ships as *"ternary beats fp16 at
  equal bytes where the budget permits T≥3"*, with the T=2 counter-example stated in the
  model card. The clean untested case is ternary-1.15B @ T=3 vs fp16-360M; no such
  checkpoint is cached.
- Also publishable: fp-parity replicates across two checkpoints — T=4 gives 1.013× (135M)
  and 1.009× (360M) at 6.633 bpw, at 9.62 dB/plane against a 9.54 dB ceiling.

## WS-9 — Architectures on demand (deferred)

Gemma / Phi / MoE in the HF loader. Per-architecture work with no shared win — pull forward
only when a specific model justifies it.

---

## Sequencing

1. **WS-1** — ladder in the CLI. Nothing else is worth shipping first.
2. **WS-2 → WS-3 → WS-4** — acquire → convert → run, the adoption spine.
3. **WS-5** — `cargo install`, documented and CI-tested. Cheap, immediate.
4. **WS-7** — K-quant import. Import before export.
5. **WS-6** — prebuilt installer. Parallelizable with 4.
6. **WS-8** — publish artifacts, after flagship results.
7. **WS-9** — on demand.

## Consequences

- The CLI gains a second fitter path; `--ladder itf` must stay byte-identical to today's
  output so no published number moves.
- `tritium-quantize` takes a dependency on the `tritium-train` STE ops. If that edge is
  unacceptable to the dependency graph (`foundation → … ` inward rule in the README), the
  ladder fitter moves down into `tritium-quantize` and `tritium-train` consumes it — decide
  at implementation time, but **one implementation only**.
- Publishing models (WS-8) creates an ongoing evidence obligation per artifact; the gate is
  what keeps that honest.
- Widening GGUF import expands the surface that must stay conformance-tested.

## Verification

- `cargo test -p tritium-quantize` — new ladder-path unit gates.
- **Cross-check gate (WS-1):** CLI output equals `crates/tritium-nn/tests/salt_ladder_ppl.rs`
  arm C tensors bit-for-bit at identical knobs, and reproduces 1.034× fp at T=3 on
  SmolLM2-135M with `TRITIUM_CORPUS=$HOME/.cache/tritium-corpora/wikitext2_400k_32k.json`.
- End-to-end CI smoke: `tritium convert HuggingFaceTB/SmolLM2-135M --planes 3 -o /tmp/b`
  then `tritium generate --model /tmp/b --prompt "The capital of France is"` — sane text.
- Clean-container install test for both tiers.
- Legacy-path regression: `tritium quantize --ladder itf …` byte-identical to today.
- Full gate before each commit: `cargo fmt --check`,
  `cargo test --workspace --exclude tritium-py`,
  `cargo clippy --workspace --all-targets -- -D warnings`.
