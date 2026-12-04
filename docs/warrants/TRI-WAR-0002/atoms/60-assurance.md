---
schema: oh.war/atom/v1
warrant_uuid: 01a069a5-139d-7730-9569-c6197ec80b19
role: assurance
jurisdiction: authored
order: 60
classification: internal
---

# Assurance

Assurance level is `controlled`. Running conversion PID, growing files, and local
validator output are performer observations only.

## Acceptance Obligations

### OBL-001 — source, data roles, harness, and coverage are exact
- **scope:** pinned Qwen revision, tokenizer, language core, MTP drafter, frozen
  three-way data split, evaluation harness, and every in-scope tensor/state item.
- **evidence:** content digests, whole-batch admission, coverage ledger, missing and
  duplicate controls, and independent manifest verification.

### OBL-002 — candidate bundles are complete, reloadable, and physically truthful
- **scope:** Compact PTQ, NearLossless PTQ, refined Pareto outputs, parent lineage,
  serialized/resident/transient bytes, and export/reload behavior.
- **evidence:** immutable artifact digests, full reparse, repeated reload identity,
  corruption controls, physical ledgers, and no-dense-materialization probes.

### OBL-003 — quality and task retention meet frozen gates without leakage
- **scope:** held-out perplexity, six tasks, score-at-budget, cap-rate, long
  generation, code, instruction following, and conditional nested audits.
- **evidence:** sealed-role verification, three refinement seeds, 95% confidence
  intervals, preregistered aggregation, and independent result recomputation.

### OBL-004 — runtime and MTP claims are physical and matched
- **scope:** CPU/CUDA native execution, RTX 4090, x86 CPU, multiple context/batch
  regimes, prefill, decode, load, memory, MTP acceptance, and serving adapters.
- **evidence:** device identity, native-kernel proof, at least 20 timed iterations,
  host/device/transient peaks, matched SALT V1 comparison, and refusal controls.

### OBL-005 — reproduction and SOTA verdicts remain bounded
- **scope:** additive-ternary comparison and global low-bit Pareto comparison.
- **evidence:** second-machine or independent reproduction, complete matched-byte
  baseline inventory, reviewer identity, source revision, and separately admitted
  pass/fail/inconclusive verdicts.

## Gate Adequacy

**Adversarial question:** could selected validation winners pass held-out gates by
chance or appear fast through warm-cache, dense fallback, omitted tensors, or
different token budgets?

Yes. Mitigations are sealed data roles, conditional nested audit, complete coverage,
physical byte ledgers, native-path probes, matched score-at-budget evaluation,
multiple runtime regimes, repeated iterations, and independent reproduction.

- **outcome:** counterexample_found, gate_strengthened
- **disposition:** no Qwen claim is admissible until all five obligations have
  independent evidence bound to this contract.

## Residual Risk

- One model family cannot prove universal ternary behavior.
- Second-machine hardware may not match RTX 4090 exactly; differences must be
  reported rather than normalized away.
- Public redistribution depends on model and dataset licenses outside this Warrant.
