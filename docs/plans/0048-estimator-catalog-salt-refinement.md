# 0048 — Estimator catalog and SALT refinement

Status: **IN PROGRESS** (2026-07-20)

- **Decision:** [ADR 0033](../adr/0033-v11-full-public-release.md)
- **Parent:** [plan 0044](./0044-v11-full-public-release.md)
- **Parallel dependency:** [plan 0043](./0043-salt-v2-sota-campaign.md)

## Goal

Make Tritium the authoritative implementation surface for ternary estimators
and production additive PTQ/refinement. Every algorithm has a hard exportable
forward, explicit backward policy, versioned identity, coverage/state
accounting and matched-byte evaluation.

## Public seams under test

- `tritium.torch.create_estimator`
- `tritium.torch.register_estimator`
- `tritium.torch.registered_estimators`
- `AnnealedSTE`, `LSQEstimator`, `TWNEstimator`, `TTQEstimator`, and
  `SparseTernaryEstimator`
- `TernaryConfig.qat(estimator=...)`
- `RefinementConfig.scale_only(...)` and `RefinementConfig.hard_pv(...)`
- `tritium.torch.refine`, `RefinementResult`, and artifact ancestry

## Step 1 — differentiable estimator catalog and plugins

- Built-in AbsMean/SALT STE remain the conformance base.
- Add annealed STE, LSQ, TWN, TTQ and explicit sparse-ternary estimators.
- Hard detached forward values must decode exactly from `{-1,0,+1}` trits and
  finite nonnegative scales; only backward surrogates may differ.
- Learned scale/threshold state is an ordinary `Parameter`, included exactly
  once in coverage and safetensors state.
- Modules sharing a latent master share one estimator instance.
- External factories register explicitly; duplicate registration fails closed.

Gate: literal hard decode, finite gradients for masters and estimator
parameters, config conversion, tied estimator identity, state/HF round-trip,
coverage and duplicate-plugin tests.

## Step 2 — production SALT reconstruction

- [x] Consume guided-Fisher/input-Hessian/forward-KL Kronecker factors without
  row-wise dense expansion; prove bit-exact solver and tensor-master parity with
  the materialized metric.
- [x] Canonically persist and bounded-reopen those per-tensor factors with
  source/evidence identity and adversarial corruption/count rejection.
- [x] Connect complete Qwen evidence namespaces to admitted checkpoint matrices
  and the resumable pure-PTQ master campaign with campaign-wide token-stream
  consistency.
- [x] Preserve standard SwiGLU QKV bias and conventional per-head Q/K RMSNorm
  constants through semantic identity, exact dense reconstruction, and
  replayable resident/packed CUDA training graphs. Qwen3.6 hybrid DeltaNet and
  gated-attention training remain a separate open integration.
- [x] Add a bounded-memory block/sliding-window evaluator with exact teacher and
  student stream identities, final-logit teacher CE/KL, complete deterministic
  multi-start selection and a strict canonical `TSV2OUT` v2 receipt. Legacy v1
  remains strictly inspectable but cannot claim runtime binding.
  - Edit `crates/tritium-quantize/src/salt_v2_output.rs` for the public frozen
    schedule/spec, streamed accumulator, metric calculation and deterministic
    restart-selection seams.
  - Edit `crates/tritium-quantize/src/salt_v2_output/codec.rs` for the bounded,
    canonical receipt encoder and fail-closed strict reopen path.
  - Edit `crates/tritium-quantize/tests/output_reconstruction.rs` for literal
    metric, traversal, teacher-drift, corruption, allocation-amplification and
    unreachable-state coverage.
  - Expected output: `cargo test -p tritium-quantize --test
    output_reconstruction` passes; `cargo clippy -p
    tritium-quantize --all-targets -- -D warnings` exits zero.
- [x] Reject activation-cache and token-stream drift across every reopened Qwen
  curvature record before planning the immutable master campaign. Expected
  output: `cargo test -p tritium-salt
  record_slot_mismatches_fail_before_source_widening` passes.
- [x] Bind the selected output candidate's final-logit evidence to its immutable
  tensor-master set through campaign-owned execution, not a caller-provided
  candidate label.
  - First vertical slice: edit
    `crates/tritium-nn/src/model/qwen35_execution.rs` to stream final logits
    directly from `Qwen35SaltV2LanguageMtpModel`, bind exact loaded-package and
    self-asserted backend identities, and emit an explicitly non-admissible
    `TSQ35EX` v1 transcript with block coverage absent and an untrusted-backend
    evidence class. Reopen must re-execute; no raw-logit constructor exists.
    A hostile caller backend may create only this lower transcript, never an
    admitted campaign receipt.
    Expected output: `cargo test -p tritium-nn
    complete_bundle_loads_and_executes_language` passes.
  - [x] Second vertical slice: the SALT package-admission capability constructs
    a built-in CPU/CUDA backend internally, reconstructs the authoritative
    preserved companion, strictly loads the selected package, and emits
    canonical `TSQ36EX` v1 evidence binding completion/campaign/admission/
    selection/source IDs, ordered master-set ID, exact package/preserved/
    manifest/config IDs, backend capabilities and physical identity, tokens,
    final logits and explicit scope/count coverage. Reopen re-executes; no
    caller backend, raw-logit or lower-transcript promotion seam exists.
    Forged lineage, consistently relabeled preserved substitution, changed
    tokens and corrupt replay evidence fail closed. Expected output: `cargo test
    -p tritium-salt
    admitted_qwen_execution_binds_campaign_packages_backend_tokens_and_outputs`
    passes. This structural test uses an explicitly test-only small, non-pinned
    Qwen configuration; successful production construction through the pinned
    Qwen3.6-27B loader remains part of the checkpoint-scale evidence item below
    and is not yet qualified.
  - [x] Bridge foundation: move ordered final-logit hashing into a shared format
    contract used byte-for-byte by both Qwen execution and output reconstruction.
    Extend each canonical `TSV2OUT` v2 candidate with its runtime-comparable
    final-logit digest and exact batch/value counts while retaining the distinct
    aggregate block-plus-logit student digest. V1 remains strictly inspectable
    but bridge-ineligible because absent runtime evidence is never synthesized.
    Freeze both evidence-domain and complete v2 goldens; strict reopen rejects
    malformed counters.
  - [x] Third vertical slice: canonical `TSQ36OB` v1 evidence strictly reopens
    `TSV2OUT` v2, derives the admissible candidate identity from immutable
    completion/campaign/admission/selection/source/master/package/preserved/
    profile/spec lineage, revalidates the current `TSQ36EX` authority and admits
    final logits only when digest plus exact batch/value counts agree. Candidate
    relabeling, changed logits, token drift, corrupt bytes and bridge-ineligible
    legacy v1 receipts fail closed. The frozen receipt reports block coverage
    absent and never treats aggregate student-output identity as a runtime-logit
    identity. Persisted bytes strictly reopen only after canonical decoding and
    a fresh bind against current admission/execution authority. Expected output:
    `cargo test -p tritium-salt
    admitted_qwen_execution_binds_campaign_packages_backend_tokens_and_outputs`
    and `cargo test -p tritium-salt
    canonical_final_logits_binding_layout_is_frozen` pass.
  - Full output-aware campaign admission remains open until the runtime seals
    the exact block/window outputs represented by the selected candidate; this
    final-logit bridge must not be presented as block reconstruction proof.
- Execute the bound output-reconstruction workflow on checkpoint-scale evidence.
- [x] Provide the real calibration producer an immutable resumable `S2KF`
  publication namespace: bounded records install atomically without overwrite,
  crash staging stays inside a managed reserved directory and outside the exact
  record namespace, byte-identical retries are idempotent, and conflicts and
  replaced roots fail closed where stable directory identity is available.
  Supported platforms durably sync both publication and staging cleanup;
  unsupported directory-sync platforms reject publication instead of claiming
  durability. Collection of the actual 506 checkpoint records remains open and
  this storage seam is not empirical proof.
- [x] Provide bounded grouped-curvature production: source-bound activation and
  output-factor batches update atomically, G128 input groups and output-row
  Fisher/KL factors preserve canonical sample selection, out-of-order worker
  shards merge to byte-identical evidence, fallible transaction copies preserve
  allocation errors, canonical dyadic state is observable and capped at 64
  segments per accumulator, and exact record geometry is preflighted before
  producer allocation. Consuming finalization installs directly into the durable
  namespace. Runtime capture from the pinned model and collection of 506 real
  records remain open.
- [x] Add pinned-Qwen capture orchestration that exposes canonical tensor
  ordinal, name, geometry, scope, role, and source identity to one runtime
  callback at a time; resumes strictly valid records without replay; rejects
  hostile or stale evidence before overwrite; publishes no active tensor after
  callback failure; validates the exact namespace; and derives an ordered
  evidence-set digest. The PyTorch/CUDA hook and empirical 506-record run remain
  open.
- [x] Expose that same orchestration through a stateful abi3 session: reopening
  preflights every present record before returning a missing task, repeated
  `next_request()` calls are idempotent, advancement requires strict durable
  acceptance of the pending ordinal, drop/reopen resumes without replay, and
  finalization freshly revalidates all 506 records before returning the native
  ordered evidence-set digest. The original callback collector now uses this
  state machine rather than maintaining a second scheduler.
- [x] Expose bounded abi3/PyTorch grouped-evidence ingestion: tensor batches are
  shape-checked and converted to canonical f32le/f64le buffers, token masks are
  strictly boolean, native accumulation releases the GIL, failed parsing or
  accumulation leaves prior state unchanged, and explicit finish atomically
  publishes one record.
- [x] Add the model-aware one-projection capture pass: forward-call order is
  retained for reused modules; input-Gram, explicitly normalized model-loss
  guided-Fisher, and a stateless single-probe softmax-Fisher Rademacher estimate
  use only output VJPs and never allocate parameter gradients. The exact
  objective ID is domain-bound into the activation-cache provenance, probe
  identity uses the global sample ordinal rather than batch boundaries,
  activation snapshots and forward-KL factor workspace have explicit byte
  ceilings, and sharded-device masks move only through bounded chunks.
  Attention masks, or shifted non-ignored labels for the causal-loss
  convention, bind the selected sample set; partial failures abort unpublished
  state; and completed state survives only retryable publication/resource
  failures.
- [x] Connect the high-level PyTorch resolver and replay loop to the native
  pinned-Qwen session. Canonical language/MTP tensor aliases resolve without
  caller relabeling; embeddings retain sparse one-task capture; and bounded
  native look-ahead groups dense projections on one model into a single
  calibration replay while preserving ordered record-at-a-time durable
  acceptance. Existing records are freshly validated and skipped without
  changing replay identity. The physical pinned-model 506-record run remains
  open.
- Keep calibration, reconstruction and validation datasets source-bound and
  disjoint where the recipe requires.

## Step 3 — separate refinement tracks

Status: **IN PROGRESS** — `convert(prepared_qat)` now emits a separately typed
inference-only `QatHardResult`, preflights every unique projection before graph
mutation, packs tied Linear/Embedding masters once and binds source-checkpoint,
recipe and compact-state identities. Built-in hard forwards now decode exact
stored f16 scales. TTQ's asymmetric positive/negative values are represented as
two honest row-scale planes and therefore require `planes=2`; the prior
per-element-scale pseudo-plane could not enter SALT. Generic QAT-hard state now
exports through the shared `export` seam into a canonical SHA-256-ledgered
safetensors bundle, strict-reloads evidence without a source model, or binds to
an explicit dense/QAT shell with tied compact storage and exact hard-state
parity. Rehashed ancestry, latent masters, estimator state, invalid B3/scales,
unknown files, corrupt payloads and wrong shells fail closed. QAT-hard
composite-reference convolution lowering now preserves packed Conv1d/Conv2d
storage and strictly binds consumer semantics through v2 export/reload. Native
no-dense-shadow packed convolution dispatch and public HF checkpoint
registration remain open; none are relabeled as PTQ. The post-PTQ refinement
lifecycle is implemented: versioned scale-only
and hard-PV/S34 recipes consume an immutable PTQ/refinement parent, use bounded
row-wise second-order fitting, optimize hard candidates against held-out
teacher loss, and emit a strict child conversion plus complete ancestry.
Training/validation batches are individually hashed, aggregate-bound, and
cross-split overlap is rejected. Strict reload and atomic export rehash the
parent, evidence, child algorithm/recipe, S34 topology, payloads, and directory
publication. Every deployment-aligned G128 child additionally carries a native
seek-backed SALT package bound to the child conversion identity; deliberately
unaligned research fixtures retain the hard conversion but cannot claim a SALT
package. Native TPVM2/TPVA1 device-PV checkpoints cannot advance campaign
selection directly: exact package materialization plus TSQ36EX/TSQ36OB-bound
execution remains the required production evidence seam. TPVA1 can now visit
the exact current named PV weights through a bounded fail-closed source API;
that API is only a materialization input and cannot stand in for child package
admission or runtime evidence.

- [x] Remove refinement from `TernaryConfig.ptq`; reject ambiguous legacy non-none
  refinement values instead of silently migrating them.
- [x] Implement `refine(parent, teacher, training, validation, config, work_dir)`.
  Scale-only, true alternating hard PV and S34 refinement are distinct child
  work identities and result discriminants.
- [x] Bind every child to its immediate parent and complete ancestry. Scale-only
  freezes trits/allocation; hard PV may change assignments only under its
  declared structure and frozen nested-prefix constraints.
- [x] Export the G128 hard package and prove reload parity; no latent residual may
  enter a PTQ claim. QAT checkpoint, QAT export, PTQ, scale-only and hard-PV
  artifacts remain separately typed. Unaligned research-only children are
  explicitly non-package artifacts.
- [x] Implement a fail-closed matched-physical-byte execution worker for
  RTN/AbsMean, GPTQ/AWQ-style second-order baselines and frozen SALT variants.
  It runs the exact retained argv recipes without a shell, measures thirty
  same-device evaluation samples, hashes every physical artifact, and rejects
  byte mismatch, identity drift, cross-device samples or artifact mutation.
- Execute that worker against final refined Qwen3.6 candidate and frozen
  evaluation ledger.

Release admission now has three separate fail-closed contracts.
`tritium.estimator-catalog-qualification.v1` binds the exact candidate wheel and
all seven built-ins, hard trits/scales, gradients/state/ties/coverage and
external-plugin rejection behavior. The installed-wheel worker emits the
retained `tritium.estimator-catalog-execution.v1` trace; the qualifier binds its
wheel hash, CPU environment and exact results into the release receipt.
`tritium.refinement-qualification.v1`
requires disjoint source-bound splits and distinct scale-only, hard-PV and S34
children with exact ancestry, held-out hard candidates, G128 native SALT
packages, strict reload and no latent residuals; it must descend from the
flagship NearLossless PTQ artifact and the estimator receipt.
`tritium.baseline-ablation-qualification.v1` freezes RTN/AbsMean,
GPTQ/AWQ-style, SALT V1 and three mechanism ablations, recomputes matched-byte
claim eligibility, and binds the exact refined model/evaluation lineage. These
contracts and producers are implemented. Raw ablation evidence now retains
each publishable recipe body, build/evaluation argv, artifact path and physical
artifact SHA-256; verifier recomputes recipe identities instead of trusting
claimed digests. Refinement receipts are derived from retained
dataset/candidate ledgers, hard-structure deltas, package identities, reload
samples and validation losses. Ablation receipts are derived from retained
matched-byte timing/residency samples and frozen recipe identities.
Executing them against the final candidate wheel and checkpoint-scale campaign
artifacts remains open.

## HF installed-candidate admission repair (2026-10-10)

Cross-front progress for plan 0047: public source
`e0d31ce898c96d7f74e90152976578cfba15c22d` binds HF QAT lifecycle and
whole-model hard-export producers/replays to the executing native stamp,
release version, candidate wheel inventory and installed payload bytes.
Schemas and numerical gates are unchanged. Before the fix, the installed
producer and validator accepted a false source and opaque non-wheel bytes;
six producer and four replay call-site cases reproduced the gap.

Twenty-four HF tests pass against fresh local and hosted candidate wheels.
Actual tiny tied-Llama training/save/AutoModel replay and whole-model hard
export/reload pass in separately invoked processes. Hosted installed-wheel
job `114193300520` and source-free job `114193300579` also pass for workflow
`38045016770`, source `e0d31ce8...`. Local portable verification confirms the
retained hosted HF receipts and artifact trees. The CUDA lane is skipped,
not qualified. This does not complete checkpoint-scale reconstruction,
refinement, model quality, distributed training, or release clearance.

Durable source/evidence record:
`docs/research/hf-candidate-provenance-2026-10-10.md` in the public repository;
local payload custody is under
`/home/brianklam/Projects/Tritium/archive/verification/hf-provenance-e0d31ce8-20261010`.
The tutorial/SmolLM2 qualifier wrappers and remaining evidence producers still
need candidate-binding audits before admitting final release receipts. No
foreign plan-0047 edits were incorporated into this commit.

## Tutorial and SmolLM2 candidate admission (2026-10-10)

Public source `8cf96e6bf39bad385353daf7d81cfa945e9073d4` extends shared
native-source/release/wheel/payload admission to the QAT tutorial producer and
replay and the pinned SmolLM2 qualifier. The guard remains Transformers-optional;
actual Torch-only QAT/resume/hard-export/replay passes with Transformers blocked.
No public schema or frozen numerical/time gate changed.

Seven of eight call-site regressions failed twice on the preceding candidate.
The clean hosted candidate passes 39 focused tests plus nine subtests. Workflow
`38046697193` passes at exact source `8cf96e6b...`; its broader installed-wheel
suite reports 152 passed/four skipped. Eight retained portable QAT/HF trees
pass separate byte/identity verification. The CUDA lane is skipped, not admitted.

Actual pinned SmolLM2 CPU PTQ/native reload/generation/ONNX replay/QAT resume
passes locally in 180.574 seconds and hosted in 165.805 seconds, below the
unchanged 300-second limit. Its continuation is repetitive: this is workflow
execution evidence, not useful language-quality or flagship SOTA evidence.
The 17.45x storage ratio covers selected dense weights versus a compact
checkpoint, not whole-model or resident/training memory. Representative
checkpoint-scale reconstruction/refinement, quality and physical/runtime gates
remain open. Remaining candidate producers still need individual binding audits.

Public record: `docs/research/tutorial-candidate-binding-2026-10-10.md`.
Durable wheels, logs, tiny receipt trees and complete local SmolLM2 output:
`/home/brianklam/Projects/Tritium/archive/verification/tutorial-binding-8cf96e6b-20261010`.
No foreign ADR-0033 or plan-0047 edits were incorporated into this progress record.

## Observability candidate admission (2026-10-10)

Public source `65d3b3c1509a3f6aa8b9e80ac0a1a53d05da8872` binds observability
producer/replay to native source, release and the executing qualifier origin,
retaining its strict wheel/inventory/telemetry contract. Six expanded admission
cases failed before repair; two pre-existing opaque-wheel rejection cases passed.
The clean local candidate passes 69 tests/nine subtests; the actual hosted
candidate passes 30 observability tests. Real adapter production and separate
installed replay pass for both candidates. Hosted source-free job `114203533029`
passes; installed job `114203533034` reports 161 passed/four skipped. Six retained
QAT/HF/observability trees pass separate portable byte/identity verification.
CUDA is skipped, not admitted. The overall workflow was still running at the
recorded observation; no full workflow or release clearance is claimed.

Important remaining issue: the observability qualifier's runtime, resident-memory
and teacher-KL extras are fixed caller samples, not source-bound measurements.
Actual adapter I/O does not qualify those values as empirical performance or
quality evidence. Resolve the measurement/evidence contract without weakening
frozen gates or rewriting v1 receipts before full diagnostics clearance.
Estimator and distributed worker candidate admission remain individual audit
targets; checkpoint-scale reconstruction/refinement and flagship gates stay open.

Record: `docs/research/observability-candidate-binding-2026-10-10.md`.
Durable wheels, telemetry trees and raw red/green/hosted evidence:
`/home/brianklam/Projects/Tritium/archive/verification/observability-binding-65d3b3c1-20261010`.
No foreign ADR-0033 or plan-0047 edits were incorporated into this progress record.

## Estimator installed-candidate admission (2026-10-10)

Public source `5ca0c91c28930197cffb35949fe065ec155db19c` applies shared
native-source/release/wheel/payload and qualifier-origin admission before the
catalog executes. Both public run and CLI entry points are covered. The seven
built-ins, numerical conditions and v1 trace schema are unchanged.

Eight admission regressions failed twice on the preceding candidate. Real CLI
execution also emitted inadmissible pass traces for false source and opaque
non-wheel bytes; those counterexamples are retained and explicitly excluded
from release evidence. Repaired CLI invocations reject both before output.
Fresh local/hosted wheels pass 56 focused/28 estimator tests respectively;
nine qualifier/verifier/workflow unit tests and normal hooks pass. Exact-source
workflow `38049581623` subsequently passed, including source-free execution;
its installed-wheel job reports 172 passed/four skipped. CUDA was skipped.

Actual seven-estimator/plugin fixture execution passes for local and hosted
candidates. Three retained traces, including actual hosted source-free execution,
pass separate identity/results verification after relocation. These tiny CPU
fixtures do not establish checkpoint-scale quality, algorithmic superiority,
distributed training or final catalog qualification. Authentic final-candidate
inventory and independent qualification/sealing remain open. Distributed worker
admission and source-bound diagnostic measurements are the next cheap audit
targets; representative PTQ/refinement, matched baselines and flagship gates
remain open. Fixed diagnostic samples must not become empirical claims.

Public record: `docs/research/estimator-candidate-binding-2026-10-10.md`.
Durable wheels, marked negative traces, valid traces and raw/hosted evidence:
`/home/brianklam/Projects/Tritium/archive/verification/estimator-binding-5ca0c91c-20261010`.
No foreign ADR-0033 or plan-0047 edits were incorporated into this progress record.

## Distributed candidate admission (2026-10-10)

Cross-front plan-0047 repair at public source
`d92f71248c710a0b096d196ada0f989a82fc13a9`: the outer qualifier force-installs
the named wheel and forwards its source/release/archive to each DDP/FSDP rank.
The frozen checkout worker verifies installed native/package bytes before its
hardware guard, without treating that external script as a wheel member.
Public qualifier arguments, v1 receipts and frozen numerical/workload/device
thresholds are unchanged.

Three preflight call-site regressions failed twice. A real pip probe also kept
the wrong same-version native source before `--force-reinstall`; afterward it
installed the requested archive. The fresh exact-source local wheel passes 36
focused tests; the official hosted wheel passes eight new preflight tests.
Eight launcher/receipt unit tests, actionlint and normal hooks pass. Five real
CLI and two actual two-rank torchrun rejection probes pass for each candidate,
with no fragments/checkpoints/qualification receipts. Three existing CPU/Gloo
DDP/FSDP resume/export and CPU bf16 Accelerate semantic tests pass locally.
These results are not two-distinct-GPU training or scaling qualification.

Exact-source workflow `38051204583` subsequently passed overall, including
installed-wheel (180 passed/four skipped) and source-free jobs. CUDA is skipped.
Completed metadata is retained separately from the initial running observation.
This local runtime uses Accelerate 1.14.0, whereas
installed CI pins 1.10.0. Source-bound diagnostics, final estimator inventory
qualification, physical multi-device training, representative refinement and
flagship gates remain open. No fixed samples may become empirical claims.

An incidental pre-push isolation defect was also reproduced in real disposable
Git fixtures: inherited repository selectors redirected scratch checkout to
the originating HEAD/index. Public fix `6e43754b9f434695190700aad9df0cff35ef23ca`
clears Git's local environment context and preserves branch/index/files in
all four tested contexts. Cargo is stubbed only in that Git-isolation test;
normal push gates are separate. This hook fix is not measured-wheel source
`d92f7124...` and its CI must not be conflated with the completed wheel workflow.

Record: `docs/research/distributed-candidate-binding-2026-10-10.md` and
`docs/research/prepush-git-context-isolation-2026-10-10.md`.
Durable candidate wheels and marked negative/semantic evidence destination:
`/home/brianklam/Projects/Tritium/archive/verification/distributed-binding-d92f7124-20261010`.
No foreign ADR-0033 or plan-0047 edits are incorporated into this progress record.

## Verification

```bash
PYTHONPATH=crates/tritium-py/python pytest -q crates/tritium-py/tests
python -m unittest scripts.tests.test_qualify_estimator_catalog
python -m unittest scripts.tests.test_qualify_refinement_campaign
python -m unittest scripts.tests.test_run_baseline_ablation
python -m unittest scripts.tests.test_qualify_baseline_ablation
python -m unittest scripts.tests.test_verify_estimator_refinement_receipt
python -m compileall -q crates/tritium-py/python/tritium
cargo fmt --check
git diff --check
```

## Measured diagnostic draft progress (2026-10-10)

Public measured source `e4a203172fe96f1fb876ef3dfc208fc325f5984a` implements a
private, non-admitted numerical witness. Three actual retained v1 receipts
reproduce fixed-counter admission; the original negative probe remains RED.
Proposed ADR 0053 is human-adoption pending. No v1 receipt was rewritten and
no producer/validator/registry release migration or qualification is claimed.

An exact-source local wheel executes the existing tied CPU SALT fixture and
retains 31 timed outputs, current Linux whole-process RSS and dense-teacher /
hard-student logits. A separate stdlib-only verifier independently derives
projection/forward/KL and telemetry scalars from raw evidence. Focused tests:
58 passed; the actual-wheel test caught and corrected the draft's mistaken
AbsMeanSTE type requirement without changing the existing default SaltSTE.
Normal hooks/actionlint pass. Local fixture observations are not flagship,
distributed, GPU, compression, optimized performance or SOTA evidence.

Record: `docs/research/measured-diagnostic-witness-draft-2026-10-10.md`.
Durable witness/wheels/logs/verifier:
`/home/brianklam/Projects/Tritium/archive/verification/diagnostic-witness-e4a20317-20261010`.
Next: human adoption, complete v2 producer/replay/registry/telemetry migration,
original-counterexample rejection, exact source-free execution, separate
verification and independent clearance. Final catalog, representative refinement,
physical multi-device/browser/performance, Qwen language/MTP, hardened serving,
OCI/security/production, final RC/model-zoo/community and second-machine/human
release obligations remain open. Foreign ADR-0033/plan-0047 edits are untouched.

## Qualification source-context repair (2026-10-10)

Public source `d9b59414412c2860f50b1cabbdbbda477ac08081` repairs inherited Git
selector redirection in twelve release qualification frontends, including the
estimator/refinement/ablation pipeline. Two real disposable-repository probes
each produced 36 failed rejection subchecks and 12 incorrect valid-source
rejections. Removing only foreign selectors corrected the minimized refinement
counterexample. The shared bounded helper now isolates child Git local context,
preserves the parent environment, and verifies original objects instead of a
replacement-ref view. No public arguments, receipt schemas or empirical gates
are changed.

The final focused suite passes 63 tests in 2.438s: 96 source-context subchecks,
three real pre-output CLI rejection probes, twelve replacement-ref rejections,
timeout/discovery negatives and existing qualifier contracts. Initial fixture
timeouts and a mistaken API-test invocation remain marked failures in retained
logs; no frozen gate was relaxed. Workflow-source, Stage-7 recipe and reproduction
Git consumers still require individual audit. This repair is not model-quality,
distributed training, physical runtime, refinement or SOTA qualification.

Previous diagnostic-record source `c102b7a9...` now has confirmed successful
completed wheel workflow 38053892865 and CI 38053892876; those are not CI for
this later repair. Proposed ADR 0053 remains human-adoption pending and the
old fixed-counter admission debt remains open.

Record: `docs/research/qualification-git-context-2026-10-10.md`.
Durable evidence:
`/home/brianklam/Projects/Tritium/archive/verification/qualification-git-context-d9b59414-20261010`.
All full-release fronts listed above remain open; no foreign ADR-0033 or
plan-0047 changes were included in this record.

## Release/Stage-7 source-context repair (2026-10-10)

Public code `595bc170d28fa9ba7e893ea8aa2da6b14825e6b3` extends the original-object,
bounded child-only Git helper to twelve additional release/source/capture
consumers. Original workflow/release counterexamples failed twice (six failures,
two errors); corrected Stage-7/capture/native tests failed twice (three failures,
one error). The minimized workflow probe confirms foreign selectors as cause.
Stage-7 retains executing-source ownership and binds its helper's exact original
committed bytes. Reproduction preflight rejects unrelated Git failures instead
of inferring repository absence. Public arguments/receipts, clean policies,
ancestry and numerical gates are unchanged.

The clean committed tree passes 136 combined contract/regression tests in
116.852s; actual workflow CLI and source-only Stage-7 probes pass. Normal commit
and push formatting/compilation/Clippy gates pass. A separate stdlib verifier
compares all 16 archived snapshots against original Git objects. Initial fixture
errors and an unintended immediate-failure Cargo invocation remain marked in
custody; corrected native tests prohibit every non-Git subprocess. Synthetic
fixture PASS messages grant no empirical release credit.

Record: `docs/research/release-source-context-2026-10-10.md`.
Durable source/log/probe evidence:
`/home/brianklam/Projects/Tritium/archive/verification/release-source-context-595bc170-20261010`.
Previous `264a7a67` hosted CI/wheels/capstone/CodeQL completed successfully;
those results do not qualify the later repair revision. Experimental metadata,
shell/build stamps remain separate audit scope; no universal provenance claim.
ADR 0053 adoption and all empirical/full-release obligations above remain open.
No foreign ADR-0033/plan-0047 edits were incorporated.

Follow-up `18d4f36970eeefee8946ae4bed1c958fcd5e1ca5` fixes wheel PR path filters:
helper-only and either regression-module-only edits now trigger wheel smoke.
Three missing-path subchecks failed twice before repair; 22 source/workflow
tests and actionlint pass. General CI already discovers the regression modules.
This follow-up changes coverage only, not receipt/qualification semantics.

## Done criterion

All catalog/plugin and production reconstruction/refinement gates pass; hard
artifact receipts feed plan 0043 without relabeling refined results as PTQ.
