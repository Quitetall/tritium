# 0047 — Hugging Face QAT/PTQ facade

Status: **IN PROGRESS** (2026-07-20)

- **Decision:** [ADR 0033](../adr/0033-v11-full-public-release.md)
- **Parent:** [plan 0044](./0044-v11-full-public-release.md)
- **Dependency:** [plan 0046](./0046-torch-dispatcher-zero-copy.md) — semantic
  dispatcher complete; native fused performance gate remains open

## Goal

Make Tritium models ordinary Hugging Face models for loading, training,
checkpointing and generation while preserving exact conversion coverage and
recipe identity. PTQ remains a separate resumable SALT workflow and cannot be
represented by a QAT checkpoint.

## Public seams under test

- `tritium.nn.TernaryEmbedding`
- `tritium.nn.TernaryConv1d` and `tritium.nn.TernaryConv2d`
- `tritium.torch.HfTritiumConfig`
- primitive `tritium.torch.prepare`, `calibrate`, `convert`, `export`, `load`,
  and `inspect`
- convenience `tritium.torch.prepare_qat` and `quantize` facades
- Hugging Face `AutoModelForCausalLM.from_pretrained`
- `PreparedModel`, `CalibrationReceipt`, `ConversionResult`,
  `QuantizationResult`, and `ExportReceipt`

## Step 1 — trainable Hugging Face QAT checkpoint

- Add tensor-only estimator identity state so `safetensors` never receives a
  Python object.
- Convert `torch.nn.Embedding` without cloning or breaking tied input/output
  weights.
- Register a lazy external Hugging Face quantization config and quantizer under
  `quant_method="tritium"`.
- Attach the exact Tritium recipe to a converted `PreTrainedModel` so native
  `save_pretrained` writes it into `config.json`.
- Rebuild ternary modules before Hugging Face loads checkpoint tensors.

Gate: a tiny tied-weight Llama model performs forward/backward/optimizer step,
saves with safe serialization, automatically reloads through
`AutoModelForCausalLM`, retains weight tying and matches logits exactly.

Implementation evidence: the compiler-free Python 3.13 wheel lane executes
`python -I -m tritium.torch.hf_lifecycle` without a checkout. Its portable
`tritium.hf-lifecycle.v1` receipt binds the exact wheel/source/release/run and
complete safe-serialization checkpoint tree, then replays AutoModel reload,
exact logits, recipe, coverage and tying. Coverage inspection re-derives aliases
after framework-native `tie_weights`, preventing stale pre-load topology from
overcounting a tied parameter. Candidate-revision CI execution remains required
for release admission.

The distinct whole-model hard-export gate is now implemented as
`tritium.hf-export-reload.v1`. The installed-only producer performs a QAT
optimizer step on the complete tiny tied Llama, hard-converts all eight unique
covered parameters, atomically exports the QAT-hard bundle, strict-reloads a
fresh Hugging Face shell and requires bit-exact logits and greedy generation.
It also proves the tied embedding/head share packed storage and that converted
modules retain no dense weight parameters. The portable registry validator
rehashes the entire artifact tree and binds it to the exact candidate wheel,
revision, release and run; the installed validator additionally replays the
strict load and model outputs.

## Step 2 — Trainer/Accelerate and distributed state

- [x] Verify Trainer and direct Accelerate steps use ordinary optimizers.
- [x] Verify single-process gradient accumulation and checkpoint/resume.
- [x] Verify CPU bf16 mixed precision and exact RNG continuation through
  Accelerate state resume. CUDA fp16 remains in the dispatcher gate and the
  distinct-device distributed lane.
- [x] Run real two-rank DDP and FSDP semantic tests on CPU/Gloo; skipped
  distributed tests are failures in the release lane. FSDP uses native sharded
  distributed-checkpoint resume. The test now also converts a committed DCP
  checkpoint to an ordinary state file on rank 0, loads it into an unwrapped
  QAT model, and safely saves a Hugging Face `model.safetensors` export with
  exact-logit parity. Direct full-state gathering from a live CPU FSDP model is
  still not supported: PyTorch 2.11 segfaults on rank 0 for both Tritium and a
  plain dense `nn.Sequential`. The checkpoint-conversion path avoids that gather;
  real two-device accelerator qualification remains a separate open gate.
- [x] Run single-device CUDA fp16 Accelerate training on the local RTX 4090,
  including isolated ternary-operator zero-transfer profiling, full-step timing,
  exact state restore and a content-addressed hardware receipt. The release
  lane retains a strict source/release/run/device/environment/workload-bound
  receipt and independently verifies its timing arithmetic and invariants.
- [ ] Run accelerator DDP/FSDP mixed-precision and throughput gates on at least
  two distinct physical devices. The current host exposes one RTX 4090, so a
  two-rank shared-device run cannot satisfy this gate.

The release validator for that run is now frozen as
`tritium.hf-distributed-qualification.v1`. It rejects duplicate physical GPU
UUIDs and requires both ordered NCCL/fp16 DDP and FSDP results, exact checkpoint
and RNG continuation, zero ternary-op host transfers, peak memory, exact
candidate wheel/model provenance, at least 100M parameters with 20 measured
steps at sequence length 128 or greater, consistent token arithmetic, and scaling
efficiency of at least 70% (DDP) and 55% (FSDP) against a bound single-device
baseline. `distributed-training` registry dispatch is live, but remains
`MISSING` until a real two-device run lands. The producer is
`scripts/qualify-hf-distributed.py`; it launches the installed-only worker under
isolated two-rank `torchrun`, measures the frozen 127,943,680-parameter workload,
restores DDP and FSDP state plus RNG, and atomically retains four rank checkpoint
files whose bytes the registry re-hashes. It creates an isolated runtime, installs
the exact candidate wheel with dependency resolution disabled, and invokes the
frozen clean-revision worker with `python -I`; custom worker or interpreter
substitution is not an admitted option.

```bash
python scripts/qualify-hf-distributed.py \
  --artifact dist-cuda/tritium_torch-1.1.0rc0-cp39-abi3-manylinux_2_28_x86_64.whl \
  --source-revision "$(git rev-parse HEAD)" \
  --release 1.1.0-rc.0 \
  --run-id two-gpu-candidate-1 \
  --output-dir evidence/hf-distributed
```

## Step 3 — resumable PTQ facade

- [x] Add a bounded-memory Rust producer seam that plans each global tensor
  master before fitting and streams its canonical Pmax payload tile by tile.
  Independent streams are byte-exact with the whole-model reference solver.
- [x] Add a canonical, bounded-reopen factorized-curvature record that binds
  source provenance, global tensor identity, geometry, and all Kronecker
  factors, then reproduces the exact tensor-master stream after restart.
- [x] Resume a pure-PTQ tensor fit from those bound identities without retaining
  or rebuilding the complete activation cache.
- [ ] Reconcile the admitted 506-matrix Qwen source and exact evidence namespace
  into the resumable content-addressed PTQ campaign, fitting only missing
  masters and sealing only after strict canonical reopen.
  This remains open pending the source-identity and preserved-workspace
  recheck in [plan 0057](./0057-qwen36-official-source-identity.md). The prior
  provisional bundle variants do not prove an admitted 506-master fit or a
  completion seal; do not treat preserved non-matrix tensor records as fitted
  masters.
- [x] Expose that expert master-campaign primitive and immutable structural
  receipt through the abi3 Python wheel without a Python-list weight bridge.
- [x] Stream selected Compact/NearLossless parent prefixes into byte-exact
  seek-backed packages and exact package admission without constructing a
  whole-model semantic package or duplicating the caller source artifact.
- [x] Convert canonical full-tile package and indexed-runtime ceilings into an
  exact plane-cardinality budget, solve verified Hessian prefix curves with a
  callback-driven compact allocator, and durably bind nested two-bit maps. The
  solver retains exact non-concave global optimality and deterministic ties;
  ragged or runtime-unindexable geometry fails closed.
- [x] Bind the Rust SALT pipeline to explicit `prepare` → `calibrate` → `convert`
  phases without a Python-list weight bridge. `quantize(model_or_id, ...)`
  composes those exact primitives. The Qwen seam admits canonical precomputed
  evidence. Ordinary PyTorch modules now stream bounded, source/data-bound
  diagonal second moments into an atomically published, strict-reload evidence
  namespace. Public `convert` now fits source/recipe/coverage-bound hard
  additive planes from that evidence, including stored-scale-correct residual
  fitting. Generic conversion now checkpoints each fitted weight independently,
  row-tiles the float64 fitter under an explicit auxiliary-tensor byte budget,
  streams plane chunks directly to durable files, strict-reloads every
  digest/ledger, lazily loads one weight at a time, resumes missing weights after
  restart and atomically seals recipe-bound state. Schema-v2 writes retain a
  tested strict reader for schema-v1 artifacts. Generic reload now binds the
  source digest and exact module aliases into inference-only Linear modules
  holding B3-packed additive trits plus f16 row scales, with no latent master or
  persistent dense decoded weight. This Python path is a semantic reference
  fallback and its transient decode is not native fused/no-shadow evidence.
  Hugging Face PTQ checkpoints now save those compact buffers through
  safetensors, reconstruct meta-safe shells through `AutoModel.from_pretrained`
  and validate B3/scale domains before inference.
  G128-aligned fitted weights now stream one tensor at a time into a strict,
  seek-backed SALT V2 package; conversion sources and packed semantics are
  reverified before atomic publication. Complete-model preservation, native
  fused dispatch and stronger factorized curvature remain open.
- [x] Expose immutable, exact-ledger `ArtifactRef`, `QuantizationResult`, and
  `ExportReceipt` records plus atomic matrix-bundle export. `complete_model`
  remains false because vision is intentionally outside the language-plus-MTP
  artifact; it is not used as a proxy for runtime readiness.
- [x] Strictly reload the two exact Tritium matrix packages by re-parsing,
  re-hashing, and re-deriving indexed-runtime bytes through the native reader.
- [x] Promote preserved tensors and the pinned, bounded, content-bound HF
  language asset catalog into the same atomically published schema-v3 directory.
- [x] Implement atomic `save_pretrained`, strict evidence-only reload, and direct
  device load of schema-v3 directories into the Qwen3.6 packed runtime. The
  native loader derives identities from `tritium.json`, verifies all eight HF
  assets and exact physical ledgers, assembles language plus MTP without dense
  matrix shadows, and supports token-ID greedy generation. CPU and feature-gated
  CUDA abi3 wheels were built and imported from fresh environments. On an RTX
  4090 the synthetic full graph streamed every matrix into final CUDA SALT V2
  allocations, emitted `device_resident_salt=true`, and generated successfully;
  the CPU wheel rejects CUDA placement explicitly. This is synthetic
  graph/packaging/device evidence; the pinned 27B run, optimized large-K kernels,
  and MTP production-oracle promotion remain open.
- [x] Remove refinement from `TernaryConfig.ptq`. PTQ can produce only a PTQ
  result; `RefinementConfig` owns separately versioned scale-only and hard-PV
  recipes. Plan 0048 now implements the `refine` primitive and strict child
  ancestry, reload, and export paths. The flagship-derived refinement receipts,
  final-candidate-wheel qualification, production Qwen execution, and the
  remaining Trainer/Accelerate, DDP/FSDP, resume, and representative-model gates
  are still open; see plan 0048 for the exact evidence boundary.

## Step 4 — phase and schema closure

- Freeze canonical Rust/Python representations for prepared state,
  calibration receipts, conversion results, artifact references, export
  receipts, coverage and errors; TypeScript fixtures land before plan 0050.
- Require explicit `inplace` on `prepare`; validate before mutation and preserve
  rollback. QAT supports additive plane counts 1, 2 and 3 before v1.1.
- Prove primitive and convenience paths emit identical recipe, coverage and
  artifact identities.
- Treat existing `prepare_qat` as a convenience compatibility seam, not the
  sole stable lifecycle.
- [x] Admit a candidate-bound installed-wheel whole-model hard export/reload
  receipt with exact model outputs, generation, tie topology and no converted
  dense-weight shadows.

## Verification

```bash
PYTHONPATH=crates/tritium-py/python pytest -q crates/tritium-py/tests
python -m compileall -q crates/tritium-py/python/tritium
cargo fmt --check
git diff --check
```

## Review

After each commit, call lamu `review_commit` with this plan as `plan_file` and
verify every finding before applying it.

## Done criterion

Tiny and representative Hugging Face causal LMs pass independent phased QAT
and PTQ lineages, Trainer/Accelerate, DDP/FSDP, resume, atomic export/reload and
generation gates. Refinement remains a separately typed plan-0048 lineage.
