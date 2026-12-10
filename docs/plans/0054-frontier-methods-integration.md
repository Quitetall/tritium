# 0054 — Frontier-methods integration (execute ADR 0035)

Status: **IN PROGRESS** (2026-10-04; several implementation tracks landed, empirical gates remain open)

- **Decision:** [ADR 0035](../adr/0035-frontier-methods-integration.md) (executing
  [ADR 0034](../adr/0034-next-gen-ternary-research.md)'s adoption decisions)
- **Constraint:** [plan 0043](./0043-salt-v2-sota-campaign.md)'s frozen thresholds,
  successive-halving protocol, token caps, PTQ/refined separation, and spend policy
  are untouched. This plan adds candidates, one preflight gate, baselines, and
  interop — nothing else.
- **User decisions bound:** native Rust ports (Python = oracle only); full sweep;
  grid enlarged by dated amendment.
- **Spend:** local hardware only, inherited from plan 0043. Nothing here authorizes
  paid compute.

## Current implementation and evidence status

This is an execution snapshot, not a completion claim. Protocols and thresholds
in plan 0043 remain binding; code presence, fixture tests, and smaller-model
measurements do not substitute for the pinned-Qwen probes or model-quality gates.

- **A — shared-forward capture:** implemented. The retained 1.7B receipt records
  24 tensors, 24 per-tensor replays versus 8 shared-forward replays, byte-identical
  records, and 516.0 s versus 605.3 s. This is a 3x replay reduction and 1.17x
  measured wall-speedup for that bounded 1.7B case. It is not a 27B cost receipt;
  the plan-0043 pinned-checkpoint collection remains open.
- **B — CAT-Q:** softened and modulated relay initialization basins are present
  in the SALT V2 solver with deterministic/objective-nonworsening tests. B3 now
  has a bounded-memory, streaming non-negative scale-refit primitive for one
  output row with fixed trits. It can project activation rows through those trits,
  convert the result to stored f16 scales, and apply canonically ordered updates
  in place without duplicating the package or allocating a target set. Public-seam
  tests exercise known-scale recovery through package application and check no
  partial mutation on invalid input. Candidate identity now hashes the exact
  parent-package digest, frozen output-reconstruction spec, initialization seed,
  canonical update targets, and exact f16 scale bits. Empty, unordered/duplicate,
  zero-parent, and nonpositive/nonfinite scale inputs fail closed. The receipt
  continues to carry that identity through the existing output candidate record;
  a borrowed typed candidate now keeps that exact update slice paired with its
  identity, and the output accumulator rejects candidates from another spec. No
  wire-format change was needed. B3 now also binds an ordered per-layer activation
  source to the frozen reconstruction spec and reads scheduled windows one layer
  at a time under one total decoded-byte budget. The source is an adapter trait,
  so disk-backed stores need not keep the full model cache resident; focused tests
  cover an independently implemented provider, alignment drift, and budget
  enforcement. This is input plumbing only: the scheduled sliding-window
  candidate generator and real-model output-receipt integration remain open. A
  tile-plane fitting primitive now maps a row-major activation matrix and
  residual dense outputs onto the package's exact 64/128/256 coefficient scale
  groups, including tiles crossing output-row boundaries; scratch and the Gram
  problem stay bounded to one allocation tile. A known-scale fixture recovers
  two shared scales with negligible residual. This still does not generate or
  rank window candidates. The fit can now emit an indexed `SaltV2ScaleUpdate`
  paired with its fit error and observation count. Exact-zero fits are mapped
  to the smallest positive f16 subnormal to satisfy candidate identity rules;
  package application and output scoring remain the final validity checks. A
  zero-fit edge case is covered. `HostSaltV2Linear` can now apply canonical
  updates directly to its resident scale arena, atomically validating indices,
  scale geometry, finiteness, and zero-scale/nonzero-trit conflicts before
  mutation. A host forward matches semantic package execution after update;
  invalid zero-scale updates preserve the original arena. This enables sequential
  CPU candidate trials without rebuilding packed-weight arenas. It is now wired
  through the host Qwen language graph: package tensor identity is retained at
  load, exactly one matching embedding/mixer/MLP/head projection is preflighted,
  and one-tensor updates mutate only that resident scale arena. A tiny two-layer
  runner test proves changed output, rejects wrong/mixed indices, and confirms a
  rejected trit-erasing scale leaves output unchanged. CUDA residents now retain
  physical package-record identity and compact allocation/rank metadata; updates
  validate first, clone only the scale arena, and publish it after all writes are
  queued. Zero-scale candidates read back only their bounded encoded plane for
  trit-erasure validation; positive candidates avoid that transfer. The exact
  temporary scale-arena byte count is returned for peak-memory accounting. A real
  CUDA test proves wrong-index and erasing candidates preserve output, a valid
  candidate changes output, and the Qwen layer graph routes to the correct CUDA
  resident. MTP update semantics remain unsupported, and the sliding-window
  candidate generator is not yet connected to this model API. The amended
  rung-2 recipe/ablation gate remains open.
  Block/window-output admission already exists via
  `Qwen36OutputScopeBindingReceipt` (`TSQ36SB`), separate from the final-logit-only
  `Qwen36AdmittedExecutionReceipt` (`TSQ36EX`).
  The first B3 implementation slice now provides a bounded-memory
  `FixedTritScaleUpdateCandidateBuilder`: it streams activation/residual windows,
  emits canonically ordered f16 updates, and binds the owned candidate to the
  frozen spec, parent digest, and seed. It derives the active tile-plane's current
  output directly from fixed trits, base scales, and activation windows, then
  derives residual targets from aligned teacher/current projection outputs while
  rejecting invalid geometry and non-finite values. Its public-seam regression
  and all 23 output-reconstruction integration tests pass. The Qwen integration
  now connects teacher/current projection outputs to that builder, materializes
  each fitted restart as a distinct immutable child, reopens and scores the
  actual child, selects the best complete output receipt, and freshly replays
  and admission-binds the selected child. The focused CPU fixture
  `admitted_qwen_execution_binds_campaign_packages_backend_tokens_and_outputs`
  passed on 2026-10-07. This is synthetic integration evidence only: it does
  not establish pinned-Qwen quality, CUDA identity/update, MTP refitting, or the
  amended Stage-7 recipe/ablation gate.
- **C — HESTIA:** the differentiable CPU op, Tape integration, temperature and
  sensitivity schedules, CUDA path, portable manifest V3, and Python estimator
  are present with focused unit/gradcheck and conformance tests. The required
  rung-2 HESTIA-versus-STE refinement experiment remains open; this is not a
  winning-method claim.
- **D — Gated DeltaNet sensitivity:** the probe set, terminal-divergence routing
  threshold, and refinement-routing rule are frozen in plan 0043. The pinned
  checkpoint probe runner and its admitted measurement receipt are absent, so
  Stage 8 still lacks this preflight evidence.
- **E — evaluation:** score-at-budget fields are present in the flagship quality
  receipt contract. The local Bonsai-27B artifact and reproduced matched-harness
  baseline remain missing.
- **F — interop:** Q2_0 g64 packing/unpacking and CompactV1 P=1 export are present
  with round-trip coverage. A seekable, chunked canonical byte-Huffman transport
  is also implemented and exposed through the CLI. TRNS v2 now adds a
  deterministic byte-rANS mode beside raw and Huffman chunks, keeps v1 readers
  compatible, and still chooses the smallest of the three encodings per chunk.
  It is outer transport only; expanded fixed-codec bytes remain the resident
  denominator, so this changes no bpw or inference claim. Physical-size report
  tests and measured corpus benefit remain open.
- **G — documentation:** ADR 0034/0035 and the plan-0043 amendment record the
  adopted directions. Remaining implementation and empirical gaps above stay
  open regardless of documentation completeness.

Next implementation priority: generate deterministic candidates for each scheduled
sliding window, stream valid activation rows and matching dense teacher outputs
through the fixed-trit projection/refit path, and validate evaluated window
outputs through the existing output-scope binding receipt. Keep
`TSQ36EX` final-logit-only; `TSQ36SB` is the fail-closed block/window coverage
seam. In parallel, freeze the Gated DeltaNet measurement artifact/receipt
producer before any probe run. No section here authorizes a full Qwen campaign
or paid compute.

**MTP scope contract discovery (2026-10-07):** the current
`OutputReconstructionScope` represents language transformer blocks and final LM
logits only; its activation-window reader is indexed by language-layer caches,
and `TSQ36SB` binds those language block/logit scopes. These seams cannot
truthfully represent MTP hidden-state or drafter-output evidence. Before adding
MTP refitting, accept [ADR 0187](../adr/0187-qwen36-mtp-output-evidence.md) and
freeze its explicit MTP scope, activation, and replay evidence in this plan; do
not encode MTP as a language block or relabel unverified draft-only outputs as
verified quality evidence. The MTP child-loader fixture remains a structural
update test only.

## Workstream A — Curvature capture cost (27B critical path)

The K-FAC pipeline is shipped (S2KF records, PyO3/PyTorch capture, resumable
session). The open cost problem: **one calibration replay per tensor** — 506 replays
at 27B. Lever: shared-forward capture.

### A1. Cost baseline at rung 2 (SmolLM2-1.7B)

- Run the existing per-tensor capture flow (`torch/ptq.py::capture_kronecker_module`
  driven per-tensor, session-style) over the 1.7B tensor set on the frozen
  128-sequence rung-1 prefix first (smoke), then the full frozen pack.
- Record into a receipt: wall time total + per tensor class, peak host/device bytes,
  artifact bytes, replay count. This is the measured denominator plan 0043's
  cost-forecast table requires (no extrapolation).
- Files: `crates/tritium-py/python/tritium/torch/ptq.py` (timing hooks only, no
  behavior change), receipt schema beside the existing capture receipts.

### A2. Shared-forward capture session

One forward pass over the calibration set feeds the S2KF builders of **every
projection consuming the same layer input** (q/k/v share the attention-norm output;
gate/up share the FFN-norm output; per block up to 7 linears collapse to ~3 distinct
input streams). Design:

- New session mode beside `Qwen36PtqEvidenceCaptureSession`
  (`crates/tritium-salt/src/qwen36_tensor_work/ptq_driver/capture.rs`): a
  *layer-group* request that names N tensors sharing one input stream; per-tensor
  S2KF specs and writers are unchanged.
- Multi-writer variant in `crates/tritium-py/src/kronecker.rs`
  (`KroneckerEvidenceBuilder` is already per-tensor — the new piece is a
  `SharedForwardCapture` that fans one activation batch into N builders and N
  output-factor VJPs from one forward) and `torch/ptq.py` (one forward hook per
  input stream instead of per module).
- **Invariants preserved (hard constraints from exploration):** S2KF payload layout
  and G128 grouping unchanged; canonical dyadic reduction keyed on global sample
  ordinals (batch boundaries/shard order stay outside identity); transactional
  atomic batch semantics per builder; `CurvatureSourceId` triple-digest binding;
  PSD-after-damping with explicit failure, never implicit diagonal fallback;
  frozen `objective_id` strings unchanged.
- Guided-Fisher note: output-factor VJPs for N tensors from one forward require N
  output-grad requests against one graph — retain the graph across the N VJP calls
  or batch them; parameter `.grad` buffers stay unallocated either way.

### A3. Equivalence golden

Shared-forward records must be **byte-identical** to per-tensor records for the same
frozen corpus and seeds. The dyadic-reduction design makes this provable; the golden
makes it enforced. Test beside
`crates/tritium-quantize/tests/kronecker_evidence_producer.rs` +
`crates/tritium-py/tests/test_kronecker_capture.py`.

### A4. Cost report → 27B forecast

A1-vs-A2 measured ratio at 1.7B fills the plan-0043 spend-forecast row for the 27B
capture (with the honest caveat that 27B layer geometry differs; the forecast states
the scaling assumption explicitly).

### A1/A4 measured results (2026-07-30, SmolLM2-1.7B, RTX 4090)

Receipt: `docs/receipts-ws-a1-cost-baseline-17b.json`; harness:
`tools/ws_a1_cost_baseline.py`. 24 tensors (8 layers x q/k/v), 64x512 = 32,768
calibration tokens, input-hessian, f32.

| path | replays | wall | peak dev bytes | artifact bytes |
|---|---:|---:|---:|---:|
| per-tensor | 24 | 605.3 s | 11.85 GB | 50,732,380 |
| shared-forward (per-layer groups) | 8 | 516.0 s | 12.06 GB | 50,732,380 |

- **Byte-identity: TRUE at 24 tensors** (A3 gate holds on the real model).
- **Replay reduction 3.0x** (q/k/v per attention stream) — the >=3x gate is MET
  exactly; wall speedup is **1.17x**, because at this scale the forward is only
  ~22% of wall (~5.6 s/replay); the replay-invariant Gram accumulation + writer
  path is ~78%. The honest A4 statement: shared-forward eliminates the
  replay-scaling term; the accumulation term is what the 27B forecast must
  price, and it does not shrink with grouping.
- **Measured constraint:** an all-24-in-one capture exceeds the bounded-snapshot
  budget (needs 302 MB vs the 256 MiB `max_capture_bytes` default) and fails
  closed — empirical confirmation that the grouping planner's residency budget
  is load-bearing. Production shape = per-layer input-stream groups.
- 27B forecast note (scaling assumption stated per plan-0043 rules): at 27B the
  forward is far more expensive per replay while the Gram cost per tensor grows
  ~linearly in columns; the forward share therefore RISES with model size, so
  the 3x replay reduction is worth strictly more at 27B than the 1.17x measured
  here. A same-harness run on a sliced 27B layer set must replace this note
  before any spend request.

**Gates (A):** A3 byte-identity green; A2 ≥3× measured replay reduction at 1.7B
(expected more from per-block sharing; report the honest number regardless);
Stage-2 perturbation-ordering gate re-run green on shared-forward artifacts; A4 row
committed. Failure mode: if byte-identity cannot hold under the multi-writer path,
record why, fall back to per-tensor capture, and let A1's measured cost drive the
27B forecast.

## Workstream B — CAT-Q mechanisms into the PTQ track

### B1. Softened-relay initialization basin

- New restart basin in `deterministic_initial_scales`
  (`crates/tritium-quantize/src/salt_v2.rs:791`): continuous soft fit of per-plane
  scales under the two-sided tanh relay
  `f(W;s,Δ) = [tanh(s(W−Δ)) + tanh(s(W+Δ))]/[2·tanh(s)]`, sharpness annealed from
  s₀=30 (CAT-Q defaults), coordinate-descent or fixed small step count
  (deterministic, seedless — basin code must be bit-repeatable), then **projected
  through the existing exact E/M solver** (`optimize_start`). The
  accept-only-if-improves guard makes the basin strictly safe.
- The relay math gets a small pure module (`salt_v2_relay.rs` or inline mod) with
  goldens against the CAT-Q reference implementation
  ([IntelChina-AI/BitTern](https://github.com/IntelChina-AI/BitTern)) on tiny
  matrices (tolerance goldens — their torch f32 vs our f32).

### B2. Learnable modulation as basin parameters

- δμ (mean shift), δα (scale refinement), δΔ (threshold refinement) exist **only
  inside the soft fit**: they shape the basin's starting point; the projected result
  is plain trits + non-negative f16 scales. Nothing stored → ADR 0028's zero-point
  ban satisfied with zero format/runtime impact. (The `SaltV2Transform` seam remains
  the documented alternative if a *stored* transform is ever justified — that is a
  new preregistration, out of scope here.)
- δα in the exact solver is `solve_scales`' job already; the basin's δα only seeds it.

### B3. Sliding-window output-reconstruction optimizer

The missing optimizer for the shipped measurement layer:

- Candidate generator behind the declared seam
  `SaltV2ExternalStage::BlockOutputReconstruction` +
  `SaltV2ModelStageDriver::run_stage`
  (`crates/tritium-quantize/src/salt_v2_model.rs:646/671`).
- Per window from `OutputReconstructionSchedule::SlidingWindows`
  (`salt_v2_output.rs`): load the window's cached activations (`ActivationCache`),
  generate **scale-refit candidates against fixed trits** for the window's tensors
  (deterministic multi-start, reusing `solve_scales` with the window-output
  objective), score each candidate via `OutputReconstructionAccumulator::observe`,
  select via `select_output_reconstruction`. Trits never change here → the
  bounded-memory one-tensor master-fit invariant survives; window residency is
  bounded by `window_size` (2–3 layers).
- **Use the existing scope-coverage admission:**
  `Qwen36OutputScopeBindingReceipt` (`TSQ36SB` v1) already binds selected block/window
  and final-logit scope evidence to a fresh sealed Qwen replay. Keep
  `Qwen36AdmittedExecutionReceipt` (`TSQ36EX` v1) final-logit-only and preserve
  `validate_transcript`'s block-output rejection there. Do not duplicate block
  coverage in that receipt. The B3 optimizer must emit fixed-trit scale updates and
  output evidence that this existing scope-binding path can validate.

**Implementation constraint discovered 2026-10-05; lineage choice resolved 2026-10-07:** the low-level scale-update
candidate and current Qwen admission path do not share a candidate identity.
`OutputReconstructionSpec::scale_update_candidate` hashes the exact updates and
parent package, while `Qwen36AdmittedExecutionReceipt::output_candidate_id` derives
the candidate identity from the admitted campaign/package lineage. The v1 scope
binder requires the selected candidate ID to equal that execution-derived ID, and
its final-logit binding replays the admitted package. Therefore B3 must not mutate
an admitted model in place and pass its output receipt to the existing binder as
though the base package had been evaluated unchanged. The user selected path 1:

1. Materialize the fixed-trit scale updates as a distinct immutable child package,
   then reopen and execute that package through an admission capability whose
   receipt binds the child and its parent.

**PTQ test seam selected 2026-10-07:** the regression that establishes the parent
artifact must use the public `tritium.torch.convert()` path, persist the resulting
artifact, and reopen it through the public artifact loader. Do not construct the
parent by calling internal fitter helpers; the test should cover the user-facing
PTQ-to-artifact boundary before exercising immutable child lineage.

The `admitted_qwen_execution_binds_campaign_packages_backend_tokens_and_outputs`
CPU fixture tests that identity chain end-to-end, including rejection of
base-output evidence mislabeled as child evidence, wrong-parent materialization,
selection-to-fit mapping, and a fresh final-logit plus scope replay of the
selected child. `complete_bundle_loads_and_executes_language_and_mtp_without_dense_matrix_shadows`
also checks child-byte mutation and parent-lineage rejection; the refined
receipt round-trip test checks the child/update/replay IDs. The production
replay method reloads through the admitted CPU/CUDA backend path. This closes
the software lineage choice and fixture-integration gap only; it does not
supply real-checkpoint execution or an admitted quality result. Base-package
`TSQ36EX` remains distinct from child candidate logits, and no caller-provided
labels are promoted.

### B4. Bookkeeping (mandatory, every variant)

- Extend `recipe_digest` (`salt_v2_model.rs:4055`) with every new `SaltV2Config`
  field (basin toggles, relay constants, window parameters) — otherwise two variants
  collide on recipe ID.
- Add ablation rows to the frozen `BASELINES` tuple in **both**
  `scripts/run-baseline-ablation.py` and
  `scripts/verify-estimator-refinement-receipt.py` (they verify in lockstep; a
  one-sided edit fails closed).
- E/M-non-increasing, P-monotonicity, and bit-identical-rerun property tests stay
  green; `NonMonotoneCandidate` rejection unchanged.

**Gates (B):** relay goldens vs BitTern; each mechanism enters the amended Stage-7
grid and must survive successive halving (thresholds unchanged); B4 lockstep
verified by the release-evidence scripts; property tests green.

## Workstream C — HESTIA into the refined track

### C1. `hestia_relax` CPU op

- New `crates/tritium-train/src/ops/hestia.rs`:
  - forward: `w̃ = Σ_q q·π_τ(q|w)`, `π_τ(q|w) = exp(−(w/γ−q)²/τ) / Σ_k exp(−(w/γ−k)²/τ)`,
    `q ∈ {−1,0,+1}`, γ = per-row AbsMean (reuse `absmean_scale_per_row`); output
    scaled back by γ.
  - vjp: analytic in both `wf` and `τ` (smooth everywhere).
- Tape method `hestia_relax(&mut self, wf, tau, rows, cols)` beside `lsq_ste`
  (`crates/tritium-train/src/tape.rs`, two-input pattern).
- Gradcheck `crates/tritium-train/tests/gradcheck_hestia.rs` copying
  `gradcheck_lsq.rs` — **both** inputs finite-differenced (no kink placement
  needed; this is a Gate-C strengthening worth a comment).

### C2. `TempSchedule` + per-tensor sensitivity

- `crates/tritium-train/src/temp.rs` (or into `lr.rs`'s module): pure
  `TempSchedule::new(tau0, tau_floor, total_steps)` with exponential decay,
  `tau(step)`; per-tensor scaling `τ_i(t) = τ̄(t)·e^(α·s_i)` with `s_i` derived from
  S2KF evidence (input-Gram trace × output-Fisher mean, normalized per HESTIA's
  standardized-sigmoid recipe). No new estimator: WS-A's artifact is the input.
- Policy wiring: `TemperatureSchedule` sibling of `BypassSchedule` in
  `crates/tritium-train/src/salt_v2_recovery.rs`; validation: τ reaches `tau_floor`
  at or before the `RecoverySchedule` Hard boundary (80%); Hard phase is untouched
  (hard exported trits + narrowed scales, `convert_qat_hard` contract unchanged).

### C3. CUDA + portable manifest V3

- Kernels `hestia_relax_forward` / `hestia_relax_backward_{w,tau}` in
  `crates/tritium-cuda/kernels/train_grad.cu`; host wrappers in
  `cuda/backend.rs`; names in `cuda/consts.rs`.
- Soft phase consumes the expectation via **dense `matmul`** on the DeviceTape (the
  packed `salt_matmul` path cannot represent soft weights; soft phase is
  training-time only, so no serving-kernel work).
- Portable manifest **V3**: `OPERATIONS_V3` adds `graph.hestia_relax`
  (`crates/tritium-spec/src/training.rs`), `data/training/v3/manifest.json` +
  `vectors/v3.json` (bit-exact f32 bit-pattern vectors incl. forward, vjp-w,
  vjp-tau, and error cases), CPU implementation in
  `crates/tritium-train/src/portable.rs`, CUDA in
  `crates/tritium-cuda/src/train/portable.rs`; conformance tests extended
  (`training_vectors.rs`, `portable_training.rs`, `portable_cpu.rs`).

### C4. Python oracle (first, cheap)

- `hestia` estimator in `crates/tritium-py/python/tritium/torch/estimators.py`
  registered beside `annealed-ste`, with its **own projection helper** (the
  `_projection` hard-forward contract does not admit a soft-expectation forward);
  flagged non-exportable while τ > floor. Used to generate the golden tensors for
  C1/C3 vectors; never the product path (native-Rust decision).

**Gates (C):** gradcheck both inputs; V3 conformance CPU+CUDA green; refined-track
A/B (hestia-relaxation vs ste-soft) on the rung-2 recipe under the unchanged
selection threshold — win, tie, or loss recorded.

## Workstream D — GDN-sensitivity preflight gate (pre-Stage-8)

### D1. Freeze the probe protocol (in the 0043 amendment, before running)

- Probe set: N DeltaNet-block matrices vs N full-attention-block matrices from the
  pinned checkpoint (N and the exact tensor list frozen in the amendment), each
  PTQ-ternarized at matched bpw with the frozen recipe while the rest of the model
  stays at source precision.
- Binding metric: **divergence growth along the recurrence** — roll the
  content-bound Qwen3.5-family reference adapter (`tritium-nn`) over frozen
  calibration sequences, record state/output divergence as a function of
  depth-in-sequence for probed vs control blocks. Per-layer weight/output MSE is
  recorded but explicitly non-binding (Ternary Mamba proxy-failure finding).
- Threshold: frozen in the amendment before any probe executes.

### D2. Routing rule (frozen with the protocol)

If GDN divergence exceeds the threshold at matched bpw: the PTQ track records the
negative honestly (plan 0043: "no is a valid result") and DeltaNet tensor classes
carry refined-track evidence expectations. Coverage policy — all 506 matrices in
scope — is unchanged either way. Probe receipts land in the evidence directory;
the routing decision is recorded before Stage-8 spend.

## Workstream E — Evaluation adoptions

### E1. Bonsai-27B-ternary baseline row

- Add `prism-ml/Ternary-Bonsai-27B-gguf` to the Stage-8 baseline matrix (amendment):
  pinned artifact digest, actual bytes, evaluated under the 0043 frozen harness.
  Reproduced-baseline rules apply (local artifact + local eval outputs; PrismML fork
  runtime documented as its serving path). F1's Q2_0 import enables the
  Tritium-side cross-check.

### E2. score@budget reporting

- Extend the frozen-harness report schema with `cap_rate` and `token_budget` fields
  alongside accuracy for thinking-mode evals (report-side only; task thresholds and
  the six-task aggregate definition unchanged).

## Workstream F — Interop + transport

### F1. Q2_0 g64 import

- `crates/tritium-format/src/q2_0.rs`: `pack_q2_0_row` / `unpack_q2_0_row`
  (group-64, f16 scale per group, 2-bit codes `{0,1,2}` → `{−1,0,+1}`), modeled on
  `rows.rs`'s TQ2_0 pair; block constants; proptest round-trip; re-export in
  `lib.rs`. Loader wiring so official llama.cpp Q2_0 artifacts run through the
  existing GGUF reader path (new tensor type ID, no byte sniffing — explicit type).

### F2. CompactV1 P=1 → Q2_0 g64 export

- Exact for P=1 profiles: trits unchanged; each G128 scale duplicates into two G64
  groups. Behind a profile-compatibility check that fails closed for P>1 or
  non-uniform plane maps. Bit-exact round-trip gate (export → import →
  reconstruction identical).

### F3. Entropy-coded outer transport

- ANS/rANS seekable outer container per plan 0043's existing scoping: transport
  only; expanded fixed-codec bytes remain the accounted resident weights; no bpw
  claim changes. (Field-proven by Neutrino's ~55% lossless ternary-lane
  compression; Tritium's zero fractions will differ — measure, don't assume.)

**Implementation:** `TRNS v2` adds per-chunk mode `2` for byte-rANS; v1 raw/Huffman
files remain readable. The normalized 256-symbol frequency table uses a total of
4096 slots, one guaranteed slot per observed symbol, largest-remainder allocation,
and ascending symbol ID as the tie-break. Frequencies are serialized as 256
little-endian `u16`s, followed by the 32-bit rANS state and renormalization bytes.
For each chunk the writer compares raw, canonical Huffman, and rANS physical
payload lengths and selects the smallest (stable tie order: raw, then Huffman,
then rANS). The seek index and per-chunk BLAKE3 digest are unchanged. This is a
transport/storage ratio only; semantic artifact identity, fixed-codec physical
size, resident accounting, and bpw continue to use the expanded bytes.

**Gates (F):** F1/F2 round-trips bit-exact; a Q2_0-g64 artifact decodes
token-identical to its TQ2_0 sibling on the acceptance prompt set; F3 accounting
rules verified by the physical-size report tests.

## Workstream G — Documentation revisions (no code)

- ADR 0024 amendment note: target ratio 2:4 → 6:8 via SlideSparse sliding-window
  decomposition (ICML 2026); checkpoint gate stands; plan-0039 trainer hook spec
  updated to 6:8 masks.
- ADR 0021 + ADR 0032 revision notes: drafter training objective = per-position KL
  to target weighted by measured target margins (acceptance-theory certificates,
  arXiv 2606.30265); tree width m selected from measured margins via the ADR 0032
  cost model; novelty claim reframed as **tree-verified** ternary spec-decode.

## Sequencing

```
Docs (authorize first):  ADR 0035 ✓ → this plan → 0043 amendment → G notes
27B critical path:       A1 → A2 → A3 → A4 ─┐
                         D1 ────────→ D2 ────┴→ Stage 8 (existing plan-0043 flow)
Rung-2 grid entry:       B1 → B2 → B3 → B4  (all before Stage-7 scoring)
Refined track:           C4 → C1 → C2 → C3  (before Stage-9 refinement selection)
Parallel:                E1, E2, F1 → F2, F3
```

Estimated effort (honest ranges, local hardware): A 4–7d (A2 is the bulk), B 6–10d
(B3 dominates), C 5–8d (V3 manifest + CUDA is half), D 2–3d + probe runtime,
E 2–4d (E1 needs the PrismML fork built locally), F 3–5d, G 1d.

## Verification protocol

Per-commit: plan 0043's protocol verbatim (narrow tests, `cargo fmt --check`,
clippy `-D warnings` on affected crates, CPU/CUDA parity + sanitizer gates where
touched, required commit reviewer with verify-before-fix, FP skips recorded).

End-to-end smoke before any rung-2 scoring: rung-1 (SmolLM2-135M) run of the full
amended pipeline — shared-forward capture → fit (new basins available) → allocate →
package → eval — green.

## Out of scope

Reopening any frozen 0043 threshold; Stage 9/10 execution; BLUT drafter training
(G documents the objective only); SlideSparse 6:8 kernels (ADR 0024's checkpoint
gate); vision/multimodal; any paid compute.
