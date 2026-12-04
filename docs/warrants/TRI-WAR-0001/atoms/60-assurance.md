---
schema: oh.war/atom/v1
warrant_uuid: 01a069a5-130f-7dc3-871d-66123b48dad8
role: assurance
jurisdiction: authored
order: 60
classification: internal
---

# Assurance

Assurance level is `controlled`. No obligation is satisfied by this draft.

## Acceptance Obligations

### OBL-001 — V3 contracts preserve legacy truth and fail closed
- **scope:** profile, artifact, solver, budget, plugin-trust, and receipt schemas.
- **evidence:** independent schema goldens, legacy-read/current-write matrix,
  corruption tests, unsupported-version refusal, and semantic API review.

### OBL-002 — BLUT owns orchestration without duplicated scheduler state
- **scope:** typed fitting stages, resource envelopes, cache, heartbeat, checkpoint,
  resume, and concurrent-run refusal.
- **evidence:** crash/restart fixture, stale-versus-fresh heartbeat controls,
  over-budget refusal, cache-identity mutation test, and BLUT plan inspection.

### OBL-003 — frontier solvers match independent mathematical expectations
- **scope:** every implemented frontier method and combination exposed by V3.
- **evidence:** clean-room provenance record, hand-worked goldens, compatible
  external-oracle comparison, property tests, and independent code review.

### OBL-004 — accelerated and out-of-core fitters preserve reference semantics
- **scope:** FP32 reference, TF32/FP16/BF16 tiers, representative tensor classes,
  and hard host/device/disk envelopes.
- **evidence:** numerical parity, determinism, peak-resource receipts, forced-OOM
  refusal, interrupted-resume identity, and physical RTX 4090 execution.

### OBL-005 — V3 storage and execution account for every physical byte
- **scope:** heterogeneous tensors, bucket repacks, folded code, entropy/radix
  transport, SALT-GGUF, CPU and CUDA direct execution.
- **evidence:** bit-exact round trips, digest mutation tests, physical ledgers,
  no-dense-materialization probes, and CPU/CUDA parity.

### OBL-006 — PyTorch users can optimize and refine without custom native code
- **scope:** inspect, plan, fit, refine, pack, load, optimize, PTQ, heal, QAT, and
  distillation on installed wheels.
- **evidence:** clean-environment tutorial, autograd/STE tests, optimizer-state
  round trip, optional-mode refusal tests, and profiler evidence.

### OBL-007 — serving adapters expose capability truth
- **scope:** vLLM, llama.cpp, Tritium Serve, and lamu adapter contract.
- **evidence:** native-path tests, missing-capability refusal, explicit fallback,
  artifact identity, and matched serving measurements.

### OBL-008 — cheap ladder closes before flagship spend
- **scope:** 135M structural, 1.7B recipe, native 2B reference, RTX 4090, x86 CPU.
- **evidence:** admitted structural, quality, runtime, physical-byte, and
  reproduction receipts for every required cell; missing cells remain unknown.

## Gate Adequacy

**Adversarial question:** could every local test pass while Tritium still emits an
unloadable, over-budget, silently dense, or statistically overfit artifact?

Yes. Local unit tests cannot establish physical memory, native-kernel use,
cross-process recovery, installed-package behavior, held-out quality, or independent
reproduction. Each obligation therefore requires at least one external seam or
physical receipt in addition to unit tests.

- **outcome:** counterexample_found, gate_strengthened
- **disposition:** obligations remain open until qualified gate definitions and
  independent evidence are bound to this exact contract.

## Residual Risk

- Search space may grow faster than available local compute.
- External serving APIs may move during implementation.
- Clean-room method behavior may differ from author implementations.
- Hardware qualification beyond RTX 4090 and x86 remains unknown until available.
