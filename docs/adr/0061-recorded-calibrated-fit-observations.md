# ADR 0061 — Recorded calibrated-fit observations

Status: **PROPOSED** (implementation candidate, 2026-10-11)

- Decider: Brian Lam; no profile freeze, empirical clearance or activation.
- Implements ADR0044 D5/D11/D12 and ADR0060; preserves ADR0057 v1.
- Inspected numerical consumer: e65cce3c78538d8ed0f1af8c242d095d94a9ce34.

## Decision candidate

Introduce Rust-owned `CalibratedFitPlan` and `CalibratedLevelsFitted` with a
separate registered `tritium.quantize.calibrated_levels_fitted@1` event. Never
describe row-specific K-FAC as the old shared raw-Gram/Identity event or change
the old event payload, identity domains, sealed roots or numerical semantics.

The plan contains the existing DirectFitPlan, expected complete immutable cache
binding, explicit full/grouped partition, damping and logical reducer budget.
The recorded entrypoint accepts that plan, actual original f32 weights, actual
immutable CalibrationCache and an existing recorder/context. It rejects an
expected/actual cache-binding mismatch, invalid source geometry, direct-fit
admission or recorder context before reducing or fitting. It reduces the actual
cache with the shared collector and calls the unchanged calibrated consumer.
Source bit identity uses ADR0057's shared digest implementation; output identities
use the existing additive semantic hash. No duplicate reducer, solver, identity,
neural forward or invented metric/cache/factor is admitted.

The event binds the executed plan, actual normalized factor views (including
source, selection, dimensions, content, counts and weight), actual source-f32
digest, Rayon pool size and ordered output levels/digests. It contains no weight,
activation, gradient or covariance arrays. A typed immutable view folds the
existing JCS/hash-chain log, checking strict payload/version, expected cache /
source / reduction-plan agreement, actual factor dimensions and shared selection,
counts/weights, original geometry and complete level/output correspondence.
CLI verify/view runs this same fold, not a duplicated CLI schema checker.

The complete expected cache binding is retained rather than separate caller
hashes. Existing cache binding and numerical plan construction share one schema
helper, so producer and observation cannot drift in their interpretations.
Replay normalization follows the existing actual JCS wire representation.

## Claim boundary and remaining integration

This is per-tensor execution evidence, not a completed model conversion or
independent refit. Actual cache ownership verifies its captured bytes, not that
the declared tokenizer/objective/teacher recipe ran. Expected original-model
identity is still declared until the engine independently consumes and checks
raw source inventory. The source-f32 digest never claims original BF16 bytes.
Replay cannot prove numerical truth from opaque digests or clear recipe,
quality, speed, physical bytes, full RSS, SOTA or release gates.

Complete Engine/QuantPlan lifecycle, calibrated log/package admission and source
equality remain next, with a versioned contract rather than fabricated v1
Direct provenance. Also required: structured/lazy factors, bounded spool/mmap/
stream decode, GPU/out-of-core fitting, actual full architecture/MTP taps,
adapter/legacy/campaign migration and independent empirical reproduction.
Other full ADR0033/0044 release requirements are unchanged.

## Verification and rollback

Compare recorded fits to the actual unchanged numerical consumer on factors
reduced from real immutable input/gradient/token/objective buffers. Cover full,
ragged grouped, input-only, dense/indexed and gather contexts; actual source,
cache/corpus/gradient/token/objective/partition/damping changes; rejection of
context/budget/registration/fit failures without a success event. Recheck sealed
log parity and tampered roots, versions, unknown fields and cross-field factor /
plan / output swaps. Generate projections and run drift, no-std, narrow tests
and canonical exact-commit checks. Preserve old v1 tests and numerical goldens.

Rollback removes only the additive candidate. Do not rewrite old logs, cache
identities, manifests or release verdicts; no independent receipt file is added.

## Implementation checkpoint

Candidate bea5a0d4f007cb9ce19e6e2d9bb2f13ef6b4c24f implements the per-tensor
entrypoint, registered event/view, CLI fold and generated JSON projections.
Corrected scoped verification passed52 tests, strict Clippy/docs/fmt/drift and
source guards. Two fixture-budget failures remain archived; only the fixture
was corrected, not production admission. Exact committed all-target/canonical
verification completed exit0 in invocation b39e40461a0845da892e93e1cbca2de8.
Normal push completed exit0 with hooks enabled; exact-source hosted CI
38113909117 completed SUCCESS. Real-model, physical backend, fuzz and performance
jobs were skipped; local ShellCheck remains unavailable. Controls/logs/exit and
hosted jobs are durably archived. This is not profile acceptance, full model
integration or empirical qualification; status remains PROPOSED.
