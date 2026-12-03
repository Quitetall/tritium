# ADR 0056 — Typed direct-level fitting

Status: **PROPOSED** (implementation candidate, 2026-10-10)

- Decider: Brian Lam; no owner acceptance or recipe/profile freeze recorded.
- Implements accepted ADR0044 D3/D5/D11; follows ADR0055 numerical ownership.

## Decision candidate

Define the per-tensor `DirectFitPlan` once in `tritium-schema`, with derived JSON
projections, explicit geometry/law/basis, numerical profile, named plane counts
and logical element limits. The quantize engine produces owned validated
`AdditiveTensor` values. Every level fits the original source at its own count;
neither codes, scales nor residuals from another level are used as its input.

Two real numerical implementations share this interface: the existing shipping
activation-aware tied-F16 ladder, and the existing free F16/F32 joint solver
applied independently to row-local groups. The latter is explicitly named
`JointIndependentGroups`: it does not implement full cross-group feedback or
output K-FAC and must not be described as the complete SALT campaign solver.
The ladder retains f32 working weights and f64 metric/feedback/search arithmetic.
There is no f64 default switch or change to legacy valid-input results.

Transform original weights and the input Gram consistently into the declared
input-axis basis before fitting, independently of scale group width. The first
candidate supports Identity and normalized Hadamard only; SignedRht remains
rejected until precision-preserving metric transforms are implemented and tested.
Output scales are rounded to their declared storage precision before constructing
the shared owned tensor; overflow is an error, never clamping or silent fallback.

Admission fails before numerical allocations on invalid layout, unadmitted group,
profile/law mismatch, unsupported codec/transport/allocation/basis, empty/duplicate
level names, invalid plane counts/options, overflow, or exceeded logical limits.
Weights and Gram must have exact shapes and finite entries; Gram symmetry and
nonnegative diagonals are checked. Fitter-specific PSD/factorization failures stay
errors. There is no fallback to an identity/plain fit without an explicit plan.

## Claim and resource boundaries

These types are candidate requests, not frozen recipe preimages, release evidence
or the whole model QuantPlan. Returned levels carry no fabricated evidence root
and do not automatically receive `LevelFit::Direct` provenance in a manifest.
That label requires the eventual typed source/sink/evidence engine to bind source,
calibration, plan, solver and output identities. Logical count limits bound the
specified source/metric/output elements, not complete solver temporary allocation,
process RSS, Rayon, driver, KV or model memory admission.

This is an implementation step in the single production engine, not a parallel
campaign pipeline. Common precision-aware feedback, unified calibration, direct-fit
allocation, typed model QuantPlan/source/sink/evidence, `.trit` package writing,
SALT/QTEA/ExTernD/TWLA/frontier GPU/out-of-core/refinement and thin entrypoint
migration remain. S34, per-tile allocation, entropy transport and new law/group
admission are not granted here. Existing schemas/artifacts/receipts remain intact.

## Verification, migration and rollback

Check each returned level against a fresh invocation of the actual selected fitter
on the original source, including a fixed case that differs from a sliced prefix.
Check legacy ladder scale/trit parity, exact stored precision, distinct basis/group
widths, original source immutability, codec roundtrip, core matmul/gather, invalid
inputs and pre-allocation limits. Run derived-projection drift, no-std schema,
strict docs, focused tests and canonical gates on the committed tree.

No model-quality, performance, physical bytes, SOTA or release gate is cleared by
these tests. Do not replace legacy callers or delete readers until the accepted
ADR0044 migration/parity gates pass. Rollback removes this additive candidate
interface and its projections; it does not rewrite any immutable evidence.
