# Tritium Software Architecture Specification

| Field | Value |
|---|---|
| Program | Tritium |
| Short name | Tritium SAS |
| Status | Draft proposal |
| Initial target | v1.1 frontier experimental lane |
| Long horizon | v1.2 native autograd and later multimodal qualification |
| Source authority | `Quitetall/tritium-research` |
| Implementation repository | `Quitetall/tritium` |

## 1. Purpose

Tritium is infrastructure for converting dense neural networks into compact or
quality-maximizing additive-ternary artifacts, refining those artifacts, and
executing them without hidden dense materialization. This specification defines
what Tritium is and shall become. It does not claim that any frontier method,
model, backend, or release gate has passed.

Tritium optimizes a measured Pareto frontier over quality, physical storage,
resident memory, latency, throughput, fitting cost, and portability. Small size is
valuable but is not the sole product identity. A candidate above four matrix bits
per weight may be certified when it is non-dominated on a frozen comparison basis.
Artifacts at or below four matrix bits per weight may additionally receive a
`compact` promotion when their whole-artifact and resident measurements support it.

## 2. Product thesis

Tritium shall make ternary research and deployment accessible through one
receipted pipeline:

```text
dense model
  -> inspect
  -> plan
  -> fit
  -> refine
  -> pack
  -> load/serve
  -> independently qualify
```

PyTorch is the authoritative training and refinement frontend for v1.1. BLUT is
the typed computational orchestrator. Tritium owns numerical solvers, formats,
kernels, and native model artifacts. OpenWarrant and Knowledge Fabric own work
authorization, institutional identity, evidence admission, and resolution.

## 3. Claim boundaries

- Pure ternary means stored learned coefficients in `{-1, 0, +1}` plus declared
  scales and metadata. Non-ternary residuals receive a separate claim.
- Logical `log2(3)` rate never supports a compression claim. Physical serialized,
  resident, and transient bytes are measured separately.
- Compile-only, emulated, synthetic, and CPU results cannot satisfy GPU,
  model-quality, physical-device, performance, or SOTA gates.
- Additive-ternary SOTA and global low-bit Pareto are separate verdicts.
- A performer report is not independent evidence. Missing evidence remains
  `UNKNOWN` and blocks any claim that requires it.

## 4. System ownership

| System | Authority |
|---|---|
| Tritium | solver math, model formats, kernels, artifacts, native receipts |
| BLUT | typed DAG execution, admission, scheduling, cache, resume, containment |
| OpenWarrant | bounded work contracts, stage dispatch, evidence and resolution |
| Knowledge Fabric | official identity, authority, lifecycle, cross-repo relations |
| PyTorch | v1.1 dynamic autograd and optimizer integration |
| vLLM, llama.cpp, Tritium Serve, lamu | serving adapters over Tritium capabilities |

OpenWarrant integration is file-native and CI-validated. Tritium runtime crates do
not depend on OpenWarrant. BLUT executes declared stages; Tritium does not duplicate
its scheduler, resource broker, cache, or durable-resume machinery.

## 5. Frontier profile architecture

### 5.1 Versioning

SALT V2 remains immutable. `salt-v3-frontier` is a new profile and artifact
contract. V3 readers may load v1/v2 through explicit compatibility adapters. V3
writers emit v3 only. No in-place mutation or downgrade export is permitted.

### 5.2 Typed heterogeneous artifacts

A v3 artifact may choose a different receipted method for each tensor. Persistent
storage records typed tensor recipes. Load planning groups or repacks them into
homogeneous execution buckets supported by selected kernels. Every repack binds
source digest, target layout, kernel capability, physical bytes, and result digest.

Validated outputs form a Pareto bundle. Hardware-aware recommendation may identify
one default candidate, but loading remains caller-selected unless
`auto_select = true` is explicit.

### 5.3 Solver families

Versioned native Rust solver interfaces shall admit:

- SALT additive ternary planes;
- QTEA-style salient residual compensation;
- ExTernD-style expanded-rank ternary factorization;
- TWLA-style activation quantization, Kronecker rotation, and inter-layer mixed
  activation precision;
- TWN, TTQ, annealed STE, and sparse-ternary hybrids;
- ratio-three folded nine-level codes;
- future registered solver plugins.

Frontier methods are clean-room mathematical implementations. Upstream source may
serve as a test oracle only when its license permits. Each implementation carries
paper/spec provenance, source-license review, patent-risk review, independent
goldens, and method-version identity.

### 5.4 Composition and search

Methods compose as typed serial stages. BLUT's semantic compiler owns ordering.
Research mode searches stage order by default. Fixed-order release mode freezes one
semantic order. Deterministic release search is preregistered and completely
receipted; adaptive and open research modes retain every trial and rejected
candidate.

Per-tensor planning may skip stages. A caller may require every stage. One residual
family is selected by default; explicit or optimizer-selected stacking is allowed
only under a distinct recipe identity with complete byte and latency accounting.
Offline-baked and runtime Kronecker rotations are distinct modes.

### 5.5 Budgets and numerics

Callers declare hard physical budgets for host RAM, VRAM, disk, artifact bytes,
resident bytes, transient bytes, fitting time, and runtime latency where relevant.
An infeasible plan fails closed and returns structured diagnostics. Any fallback
requires an explicitly named caller profile.

FP32 deterministic execution is the reference fitter. TF32, FP16, and BF16 fast
tiers require parity and bounded-error gates before use in a certified profile.

## 6. Public interface

Frontends expose explicit phases plus one facade:

```text
inspect(model, policy) -> Inspection
plan(inspection, constraints) -> OptimizationPlan
fit(plan) -> FittedBundle
refine(bundle, refinement) -> RefinedBundle
pack(bundle, format) -> ArtifactBundle
load(artifact, selection) -> Model
optimize(model, policy) -> ArtifactBundle
```

Policy exposes profile, ordering mode, search mode, residual policy, rotation mode,
numerics tier, resource budget, quality floor, fallback profile, and explicit
automatic selection.

PyTorch owns v1.1 autograd, STE, hybrid FP16/FP32 updates, PTQ, optional healing,
QAT, and distillation. Rust-native dynamic autograd is a v1.2 objective. Burn,
Candle, and ONNX adapters share validated semantics rather than defining competing
quantization behavior.

## 7. Execution and evidence

Every BLUT stage declares typed ports, CPU, RAM, VRAM, disk and calibration
dimensions, cost terms, capability requirements, stop conditions, checkpoint
boundaries, cache identity, and expected outputs. Checkpoints occur at validation
boundaries. Resume keys bind stage recipe and input digests. Fresh heartbeats refuse
concurrent execution; stale heartbeats permit explicit recovery.

Every solver stage emits a receipt containing method versions, inputs, outputs,
physical budgets, actual resource peaks, metrics, decisions, rejected candidates,
and lineage. Trial history is append-only.

## 8. Data and evaluation

Each campaign freezes three disjoint roles:

1. calibration data fits tensors;
2. validation data selects methods, order, and profile;
3. held-out data remains sealed until final qualification.

Held-out results never feed optimizer search. Conditional three-fold nested
evaluation runs on cheap model rungs or ambiguous finalists when 95% confidence
intervals overlap or a preregistered selection-margin trigger fires.

Qwen3.6-27B refined qualification inherits these gates:

- relative held-out perplexity increase no greater than 1.0% versus BF16;
- mean task loss no greater than 0.5 percentage points;
- per-task loss no greater than 1.0 percentage point;
- 95% confidence intervals do not cross failure thresholds;
- score-at-budget and cap-rate are reported;
- native runtime is no more than 10% slower than SALT V1;
- MTP path demonstrates measured speedup greater than 1.0x.

Matched baselines use the same model, data, workload, hardware, software revision,
and physical accounting. SOTA claims require second-machine or independent
reproduction.

## 9. Serving, hardware, and model coverage

Serving adapters share a capability-gated interface. Order of implementation is
vLLM, llama.cpp, Tritium Serve, lamu, then additional systems. Unsupported native
execution fails closed. Reference fallback is explicit and never silent.

Deep qualification begins with RTX 4090 and x86 CPU. Datacenter CUDA, ROCm, Metal,
WebGPU, WASM, and edge hardware follow in separately receipted cells.

Schema and coverage accounting represent language, MTP, vision, projector,
connector, and hybrid-recurrent tensors now. Initial qualification covers language,
MTP, transformer, and hybrid-recurrent paths. Multimodal runtime and quality gates
remain later objectives.

## 10. Plugin trust and supply chain

- Experimental plugins execute sandboxed, emit receipts, and cannot support public
  claims.
- Registered plugins pass schema, conformance, provenance, and refusal tests.
- Certified plugins receive signed independent review and become release-eligible.

Artifacts bind source, model, tokenizer, data, recipe, build, machine, device, and
run identities. Secrets, private weights, and unauthorized redistributable payloads
never enter repository history.

## 98. Objectives and phased roadmap

### Phase 0 — Controlled program records

Deliver Tritium SAS, supporting ADRs, architecture Warrant, Qwen qualification
Warrant, and file-native OpenWarrant checks.

Exit:

- one proposed Tritium SAS and both bounded Warrants compile without generated-view drift.

### Phase 1 — V3 contracts

Deliver v3 profile/artifact schemas, solver interface, trust registry, physical
budget vector, and stage/Pareto receipt schemas.

Exit:

- contract goldens, backward-read tests, corruption tests, and refusal tests pass.

### Phase 2 — BLUT execution adapter

Deliver typed solver stages, resource admission, search/fixed ordering, cache,
heartbeat, checkpoint, and recovery integration.

Exit:

- bounded fixture resumes after interruption and refuses over-budget or concurrent execution.

### Phase 3 — Frontier solver families

Deliver clean-room SALT, QTEA-style, ExTernD-style, TWLA-style, TWN, TTQ,
sparse-ternary, rotation, and folded-code candidates.

Exit:

- every candidate passes independent math goldens and emits complete provenance receipts.

### Phase 4 — GPU and out-of-core fitting

Deliver deterministic FP32 reference plus gated accelerated tiers and bounded
out-of-core model conversion.

Exit:

- representative large tensors fit within declared RAM/VRAM/disk envelopes with reference parity.

### Phase 5 — V3 artifact and runtime

Deliver heterogeneous storage, execution-bucket compiler, entropy/radix transport,
seek-backed SALT-GGUF, and direct CPU/CUDA kernels.

Exit:

- packed round trips, physical accounting, CPU/CUDA parity, and no-dense-materialization gates pass.

### Phase 6 — PyTorch and refinement

Deliver high-level PTQ, healing, QAT, distillation, visualization, and one-call
optimization facade.

Exit:

- installed-wheel tutorial converts and refines a frozen model without custom CUDA/C++ code.

### Phase 7 — Serving integrations

Deliver vLLM and llama.cpp adapters, Tritium Serve integration, lamu integration,
capability negotiation, and explicit fallback behavior.

Exit:

- matched serving harness passes native execution and refusal tests on qualified backends.

### Phase 8 — Hardware and model ladder

Qualify 135M structural, 1.7B recipe, and 2B native-reference rungs on RTX 4090 and
x86 CPU before wider hardware cells.

Exit:

- all cheap-rung structural, quality, runtime, physical-byte, and reproduction gates pass.

### Phase 9 — Qwen frontier qualification

Produce language-plus-MTP Pareto artifacts and run frozen quality, runtime,
physical-byte, serving, and independent-reproduction gates.

Exit:

- Qwen verdicts are independently admitted as pass, fail, or inconclusive with no unknown promoted to pass.

### Phase 10 — Native autograd and multimodal qualification

Deliver Rust dynamic autograd, Burn/Candle parity, and qualified multimodal paths.

Exit:

- native training and multimodal artifacts pass their own public contract, quality, runtime, and hardware matrices.

## 99. Governance

SAS revisions are proposed by contributors and accepted only through human
OpenWarrant authority. Architecture changes require ADRs. Bounded implementation
uses Warrants tracing exact requirements and roadmap phases. Progress cannot amend
an authorized contract. Generated projections are compiled and drift-checked.

Local-first execution is default. No paid or cloud compute occurs without explicit
authorization. Existing long-running campaigns are isolated from unrelated fitting
work. Code and cheap model fixtures precede expensive model-scale compute unless
compute is the demonstrated blocker.

## 106. Architecture requirements index

| ID | Requirement |
|---|---|
| TRI-SAS-RQ-001 | Tritium optimizes a measured quality, physical-resource, and runtime Pareto frontier |
| TRI-SAS-RQ-002 | Pure ternary and residual-bearing artifacts carry distinct claims |
| TRI-SAS-RQ-003 | SALT V2 remains immutable |
| TRI-SAS-RQ-004 | V3 reads supported legacy artifacts and writes only V3 |
| TRI-SAS-RQ-005 | V3 represents heterogeneous typed tensor recipes |
| TRI-SAS-RQ-006 | Runtime bucket compilation is digest-bound and receipted |
| TRI-SAS-RQ-007 | Compression claims use measured physical bytes |
| TRI-SAS-RQ-008 | Certification has no universal bpw ceiling and compact promotion requires at most 4.0 matrix bpw |
| TRI-SAS-RQ-010 | Solver extension uses a versioned native Rust interface |
| TRI-SAS-RQ-011 | Frontier solver families are first-class typed candidates |
| TRI-SAS-RQ-012 | Frontier methods use clean-room implementations with provenance review |
| TRI-SAS-RQ-013 | Plugins use experimental, registered, and certified trust tiers |
| TRI-SAS-RQ-014 | Every stage emits lineage, decision, rejection, and resource receipts |
| TRI-SAS-RQ-015 | Validated outputs form a Pareto bundle with explicit automatic selection |
| TRI-SAS-RQ-020 | BLUT owns typed computational orchestration |
| TRI-SAS-RQ-021 | Every computational stage declares a hard resource envelope |
| TRI-SAS-RQ-022 | Cache, heartbeat, checkpoint, and resume bind exact recipe and input identity |
| TRI-SAS-RQ-023 | Research supports searched order and release supports fixed semantic order |
| TRI-SAS-RQ-024 | Per-tensor stage skipping and mandatory-stage policy are explicit |
| TRI-SAS-RQ-025 | Infeasible hard budgets fail closed and fallback requires caller choice |
| TRI-SAS-RQ-026 | Accelerated numerics require parity against deterministic FP32 reference |
| TRI-SAS-RQ-030 | PyTorch is the authoritative v1.1 autograd frontend |
| TRI-SAS-RQ-031 | Explicit inspect, plan, fit, refine, pack, load, and optimize APIs exist |
| TRI-SAS-RQ-032 | PTQ, healing, QAT, and distillation remain separately selectable |
| TRI-SAS-RQ-033 | Rust-native dynamic autograd is a later independently gated objective |
| TRI-SAS-RQ-034 | Burn, Candle, and ONNX adapters share validated semantics |
| TRI-SAS-RQ-040 | Serving systems integrate through one capability-gated adapter contract |
| TRI-SAS-RQ-041 | vLLM and llama.cpp precede Tritium Serve, lamu, and additional adapters |
| TRI-SAS-RQ-042 | Unsupported native execution fails closed and fallback is never silent |
| TRI-SAS-RQ-050 | RTX 4090 and x86 CPU are the first deep hardware qualification cells |
| TRI-SAS-RQ-051 | All multimodal tensor paths are represented before multimodal claims are qualified |
| TRI-SAS-RQ-060 | Calibration, validation, and held-out data have sealed disjoint roles |
| TRI-SAS-RQ-061 | Ambiguous selections receive conditional three-fold nested evaluation |
| TRI-SAS-RQ-062 | Qwen quality gates retain frozen perplexity, task, and confidence thresholds |
| TRI-SAS-RQ-063 | Qwen runtime gates retain SALT V1 and MTP speed thresholds |
| TRI-SAS-RQ-064 | SOTA claims require matched baselines and independent reproduction |
| TRI-SAS-RQ-065 | Additive-ternary SOTA and global low-bit Pareto are separate verdicts |
| TRI-SAS-RQ-070 | OpenWarrant and Knowledge Fabric own authorization and resolution |
| TRI-SAS-RQ-071 | Missing required evidence remains unknown and blocks resolution |
| TRI-SAS-RQ-072 | Generated governance projections are never edited directly |
| TRI-SAS-RQ-073 | Public promotion requires shipped code and admissible independent evidence |
| TRI-SAS-RQ-074 | Secrets, private weights, and unauthorized payloads never enter repository history |
| TRI-SAS-RQ-080 | Paid or cloud compute requires explicit authorization |
| TRI-SAS-RQ-081 | Existing campaigns are isolated from unrelated execution |
| TRI-SAS-RQ-082 | Code and cheap fixtures precede expensive model-scale compute |
