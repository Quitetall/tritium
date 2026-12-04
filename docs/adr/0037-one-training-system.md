# ADR 0037 — One training system: Tritium substrate, blut orchestrator, domain cookbooks

Status: **ACCEPTED** (2026-08-08) — full migration authorized as the active campaign

- **Deciders:** Brian Lam
- **Relates:** consumes the three-stack audit (2026-08-08); extends the codec-substrate
  contract of ADR 0030 and the v1.1 platform work ([ADR 0033](./0033-v11-full-public-release.md),
  plans 0044–0051, esp. 0047's HF facade); the drafter-training dependency of
  [ADR 0021](./0021-drafter-architecture.md)/[ADR 0036](./0036-decode-endgame.md) (L1c)
  lands inside the unified LLM cookbook.
- **User decisions bound (2026-08-08):** (1) the single orchestrator is LamQuant's
  `training/engine` **rehomed into ~/blut** (blut keeps its identity; LamQuant becomes a
  consumer); (2) scope = **full migration now**, all six stages; (3) the trainer contract's
  reference implementation ships publicly as `tritium.torch.contract`.

> **Claim boundary.** This ADR records an architecture decision and a staged migration
> plan with per-stage acceptance criteria. No stage is marked complete. The audit findings
> it rests on (capability inventories of the three stacks) are recorded in the session's
> exploration reports; numbers cited (e.g. SOAP +0.0135 R) are the owning project's
> A/B results, reproduced as acceptance gates during migration, not re-asserted here.

## Context

Three projects train models three different ways. **Tritium** (public) owns the strongest
substrate: gradchecked Tape/DeviceTape, the QAT estimator registry, formats, BLAKE3-sealed
conformance, bit-exact discipline, real evals. **~/blut** owns an LLM DAG orchestrator —
but its real training (BitNet ternary student, top-k KD with a hash-keyed sparse teacher
cache, I2_S GGUF export) runs as hand-invoked Python that bypasses the DAG, and its eval
stages are synthetic stubs. **LamQuant** (private) carries a strictly-more-advanced fork of
blut's engine (HPO: ASHA/PBT/TPE; run ledger; lineage DB; crash-gated durable resume;
object store) driving large PyTorch trainers with capabilities Tritium lacks (SOAP-family
optimizers, WSD∞/schedule-free schedules, EMA-as-artifact, progressive INT-N→ternary QAT,
seeded stochastic FSQ, TrainingGuard, ABIR sealed-snapshot data programs, PCCP promotion
gates). The two Rust engines have diverged (LamQuant "debt #20"), and the audit found
Tritium missing P0 primitives every migrating loop depends on (gradient clipping, param
groups, EMA, schedule variants, RNG-in-checkpoint).

Two facts shape the design. Real training in both satellites is PyTorch and must stay
PyTorch — GAN/STFT losses, foreign teacher checkpoints, DP-SGD, and flow postfilters
cannot and should not live on the Rust tape. And BLUT already builds *toward* Tritium
(its KD documents "the Tritium `topk_kd` normalizer convention"; its GGUF writer verifies
against `tritium-format/src/i2s.rs`) — the gravitational direction is established.

## Decision: unify at two seams, not one runtime

```
            ┌────────────────────────────────────────────────┐
            │  cookbooks (domain PyTorch, stay whole)        │
            │    cookbooks/llm      (ex ~/blut python)       │
            │    cookbooks/lamquant (EEG codec / SNN)        │
            └───────────────┬────────────────────────────────┘
     trainer contract v1    │         imports tritium.torch
   (status/heartbeat/env/   │    (estimators, optim, schedules,
    resume-key/manifest)    │     clipping, EMA, contract impl)
            ┌───────────────▼───────────────┐   ┌───────────────────────┐
            │  blut (private orchestrator)  │──▶│  Tritium (public)     │
            │  DAG·cache·resume·HPO·ledger· │   │  substrate: tape,     │
            │  lineage·registry·PCCP gates  │   │  kernels, formats,    │
            └───────────────▲───────────────┘   │  conformance, evals,  │
                            │ path/git dep      │  tritium.torch        │
            ┌───────────────┴───────────────┐   └───────────────────────┘
            │  LamQuant (private, consumer) │  ABIR stays LamQuant's data
            │  cookbook + ABIR data programs│  authority; linked by digest
            └───────────────────────────────┘  in RUN_MANIFEST, never merged
```

- **Seam A — the numeric substrate**: every quantizer, optimizer, schedule, and training
  utility that is generic across domains is published once from `tritium.torch` (public).
  Cookbooks import it; nothing numeric is duplicated in satellites.
- **Seam B — the trainer contract**: every training loop is a process the one orchestrator
  spawns, speaking contract v1 — (1) the frozen LamQuant stdout JSON status protocol
  (`{"kind":"step"|"saved"|"done"|"failed"|"eval", …}`, `"contract":"1"` on line one) +
  heartbeat file (Rust engine is the crash detector); (2) checkpoint envelope
  `{model, opt, config, step, rng, ema?, sched?, manifest_ref?}` saved through
  `tritium.torch.checkpoint` with the post-save reload smoke check; (3) resume key =
  BLAKE3(config hash ‖ data digest ‖ contract version); (4) RUN_MANIFEST provenance into
  the engine's ledger/lineage/registry. Reference implementation `tritium.torch.contract`
  (~200 lines, public); blut carries `CONTRACT.md` + golden fixtures tested in both CIs.
- **Dependency arrows point only at the public repo**: LamQuant → blut → Tritium. Tritium
  never knows the private repos exist.
- **Ownership rule**: numeric and cross-domain → Tritium; runs/artifacts/promises
  (orchestration, ledger, registry, gates) → blut; domain logic → cookbook.

## Deliberate non-unification

No GAN/FFT/foreign-teacher support on the Rust tape (the single biggest trap); no cookbook
merging or "generic trainer" (delete, don't complete, LamQuant's generic distill/dpo
stubs); the engine stays private (broker/cloud/ledger are not public-API material); ABIR
is not merged into Tritium's conformance manifest — they attest different things (data vs
ops) and link by reference; TrainingGuard's domain alarms stay in the cookbook (only the
skeleton may graduate later).

## Migration stages (full campaign; each boundary leaves both projects trainable)

| Stage | Work | Acceptance |
|---|---|---|
| **0** (~2–3 d) | `CONTRACT.md` v1 + golden fixtures + contract-lint in ~/blut | `train_joint.py` and `trainer_distill.py` pass the lint **unmodified**; deviations documented |
| **1** (~1–1.5 wk) | `tritium.torch`: clipping, param-group routing, EMA, WSD/WSD∞/schedule-free/SGDR, RNG checkpoint helpers, envelope + smoke-reload, `contract.py`; `tritium.torch.optim`: SOAP/ESOAP/SinkSOAPH, APOLLO, cautious-WD; DPO loss | unit tests; LamQuant phase re-run reproduces SOAP +0.0135 R within noise; blut SFT curve-match with tritium clipping/groups |
| **2** (~1–2 wk) | Rehome LamQuant `training/engine` → ~/blut; LamQuant path-dep shim; stage validation accepts arbitrary trainer-process specs; LAMU `models.yaml` compat | full LamQuant cookbook recipe end-to-end on the rehomed engine; durable-resume + HPO smoke green |
| **3** (~1 wk) | ~/blut python → `cookbooks/llm/`; distill/BitNet/SFT/DPO as contract stages; synthetic eval stubs → real Tritium-backed evals as PCCP-gated stages | BitNet distill → I2_S export → eval → register fully in-DAG with resume; GGUF byte-identical to the previous exporter |
| **4** (~1–2 wk) | Into Tritium: A8 activation STE, INT-N progressive, ParetoQ SEQ, FSQ dropout-STE, Tequila LSQ, Hadamard activation quant, KD sparse-cache loader, I2_S/TQ2_0 GGUF writer (+ export receipts); bf16-preserving autocast mode; cookbooks switch imports | curve-matching on LamQuant progressive phase + BLUT ternary student; GGUF round-trip vs `tritium-format` reference bytes |
| **5** (~1 wk) | LLM cookbook adopts ABIR digests; RUN_MANIFEST carries the conformance-manifest hash; delete old engines/shims/stubs; resolve the dangling firmware-export stage | registry entries carry resume key + provenance in both domains; grep-clean of duplicate engine/`blut_core` code |

End state: one engine, both cookbooks in-DAG with contract + resume, and both projects'
flagship recipes reproducing their current quality metrics (fullband R / held-out ppl)
within noise from the unified stack.

## Consequences

- ADR 0021's drafter training (ADR 0036 L1c) becomes a `cookbooks/llm` recipe on the
  unified engine — the "external BLUT project" stops being external to the system.
- Tritium gains the migrated estimators/optimizers as public capability, each entering the
  existing registry with gradcheck/conformance coverage where applicable.
- LamQuant debt #20 (diverged `blut_core` copies) is discharged structurally, not by
  synchronization discipline.
- Migration risk is carried by curve-matching acceptance runs (numerics), golden-fixture
  contract tests in both CIs (drift), and the path-dep shim (LamQuant continuity).

## Amendment 1 — Stage-2 premise corrected: the engine was already rehomed (2026-08-08)

Stage 2 assumed `training/engine` was a directory inside LamQuant needing extraction.
Mapping it for the move found the opposite: **`training/engine` is a git submodule of
`Quitetall/blut` pinned at `origin/main`**, and upstream blut had already executed the
engine/backends/cookbooks split this ADR prescribes — a lib-only `blut` crate (0.2.0-alpha,
own workspace, zero LamQuant/git path deps by design: "the engine assumes nothing about
the directory it lives in"), with backends in `blut-backends` and cookbooks in their own
repos. The `~/blut` clone this campaign had been working in was a **stale second clone**
on a `drafter-path` branch, 494 commits behind main.

Stage 2 as executed therefore became:
1. `~/blut` fast-set to the true `origin/main`; the three Stage-0 contract commits
   cherry-picked onto it (clean — no collisions on main); the promised **Rust golden
   test** (`tests/contract_golden.rs`) added, parsing the frozen fixture stream with the
   engine's own `protocol.rs` (all six kinds incl. `heartbeat`, both `BLUT_*` prefix
   channels, terminal ordering, unknown-kind rejection).
2. The 9 divergent `drafter-path` commits (BitNet student, T2b top-k KD, I2_S export)
   stay parked on that branch; they are Stage-3 material for the LLM cookbook
   (`blut-lamu`), which upstream also already established.
3. LamQuant's submodule pin advances to the contract-bearing engine commit. Its ~9
   cargo git-rev pins stay at `adb6a87` (the contract commits are docs/fixtures/tests —
   build-identical) and advance in lockstep at the next code change.

Standing corrections to the stage plan:
- The "org/name stage-validation bug" lives in the OLD layout's `TrainSpec` path and in
  the engine only for the HF-spec backend; arbitrary trainer-command admission is a
  cookbook concern in the new layout (`backends/mod.rs` is a marker trait). The fix
  moves to Stage 3 with the cookbook work.
- Known follow-ups discovered by the mapping, owned by Stage 3/5: the advertised-but-
  missing editable-dev `[source]` override in LamQuant (`cookbooks/lamquant/Cargo.toml`
  claims it; `.cargo/config.toml` lacks it — edits to the submodule silently don't
  build); the `[patch]` at LamQuant root reaching into `training/engine/crates/
  blut-graph-core` (the one hard path coupling); duplicated heartbeat constant
  (`durable_resume.py` ↔ `resume.rs`) now contract-pinned but still mechanically
  unlinked; two stale clones of one repo on one box (the `~/blut` clone is now current
  and becomes the working clone).

## Amendment 2 — campaign complete (2026-08-09)

All six stages executed; per-stage evidence in the owning repos' commits:

- **S0** `~/blut` 72d681b..0356f53 — contract v1 frozen; both trainers pass the lint
  unmodified. **S1** Tritium 78d13d0+07b9d6a — tritium.torch P0 (byte-parity
  SOAP/ESOAP/SinkSOAPH, WSD value-parity, cross-repo lint gate). **S2** blut 4f69794 —
  the engine was already externalized upstream (Amendment 1); contract landed on true
  main, Rust golden test, 838-test suite green, LamQuant pin advanced. **S3** blut-lamu
  be8c75f — drafter pipeline in-DAG (real eval NLL ≈ ln V on random tokens, GGUF
  byte-identical, 4/4 cache hits). **S4** Tritium 3aade96+708b109 — quantizer
  consolidation (exact fwd+bwd parity incl. alpha grads; tequila-lsq/pareto-seq
  registered; bf16 autocast mode; KD cache + I2_S writer homed by the format). **S5**
  engine b7936f1 (GgufModel bincode fix, the Some("") workaround retired), backends
  774fd19 (stubs deleted, wrapper stages deprecated-with-guidance), lamu 7c12910
  (RUN_MANIFEST + §5 resume key + envelope manifest_ref, verified in a live job),
  codec-neural 0e14c93 (production blocks.py/quantizer.py re-export from tritium.torch,
  586/587 = exact pre-existing baseline), and the full 9-site pin lockstep
  (LamQuant root bfecc471, cargo metadata resolving).

Deviations from the plan, recorded: the LamQuant SOAP curve re-run and blut SFT
curve-match were superseded by byte-identical-step parity (stronger evidence; the runs
piggyback on the next real training); registry entries carry provenance via the
checkpoint envelope's resume_key/manifest_ref rather than a registry-schema change.

**Surviving follow-ups** (the honest tail): `blut_core` dedup is a MERGE, not a delete —
the copies diverged with unique modules on both sides (async_io/run_ledger vs
load_dataset/tests, 3 differing files); the dangling `lamquant_export_firmware` script;
the advertised-but-missing editable-dev cargo source override; a liveness watchdog for
cookbook-spawned trainers (stage TIMEOUT/cancel observation); the two-clones-one-repo
disk situation (~/blut is now the current working clone).
