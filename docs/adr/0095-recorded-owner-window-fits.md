# Recorded owner window fits and strict replay

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends 0093–0094
and the existing recorded-fit discipline without relabeling K-FAC or v1 events.

Add `OwnerScoreFitPlan` and `OwnerScoreLevelsFitted` to the shared schema and a
separate `tritium.quantize.owner_score_levels_fitted@1` event. The plan binds
the direct controller, complete ordered immutable cache bindings and window
weights, damping, reducer limits and a positive row-observation count ceiling.
Repeated caches remain intentional; contexts may differ but source, tensor,
scalar-window estimator, tokenizer and objective must agree.

Verify expected/actual complete bindings, common source/geometry, controller
admission, row-observation admission and recorder context before numerical work.
Admit safe JSON integers and lossless canonical round-trip of executed floating
options before fitting; never emit a rounded description of a different request.
Reuse the common cache identity implementation and deterministic reducer/direct
fitter. Capture each actual completed row metric identity during the same fit
pass, not by reducing again. Emit only after all levels and their actual shared
semantic identities succeed. No partial success event or implicit fallback.

The observation contains the actual source-f32 digest, typed metric stream ID,
ordered complete row identities and their aggregate identity, active Rayon
pool size and ordered fitted output identities. It contains no source weights,
adjoints or covariance arrays. Source-f32 bytes are not original BF16 file bytes.
All IDs are content references, not qualification receipts or authorization.

Move the existing runtime window/limit vocabulary into schema with unchanged
Rust re-exports. Share the ADR0093 canonical CBOR cache-content hash through
format so capture and evidence replay recompute the same cache identity. Share
the ADR0094 metric-stream hash through evidence so producer and fold cannot
drift; do not change its preimage or old f32/cache IDs. Row inventory domain is
`tritium.owner-window.row-inventory.v1`: stream ID, column count and row count
u64 LE, then each ordered row ordinal u64 LE and 32-byte row metric ID. Require
exact ordinal coverage, nonzero unique row IDs and the recomputed inventory ID.

The typed fold rechecks sealed-log integrity, canonical strict payload/version,
plan/cache-content/stream/inventory and output correspondence. CLI verification
uses that fold. It can check declared content references but cannot establish
that opaque numerical digests are true without cache replay/refitting. Existing
plain and K-FAC model lifecycles reject owner-score fit children until a new
complete owner-model lifecycle explicitly admits them. A standalone fit record
must not grant model Direct provenance or public-release status.

Check actual mixed owner caches, complete row/level fitting, sealed replay,
source/cache/objective/window order/weight/damping changes, actual Rayon pools,
source and output digests, malformed/nonfinite/count/budget/context rejection,
unknown fields and versions, typed emission atomicity and cryptographically
valid but inconsistent records. Generate projections, test bare-metal no_std,
and preserve old numerical/artifact/record identities.

Complete model-engine source verification, owner-cache providers, HF conversion
and sealed package admission remain next. Qualified probe profiles, immutable
recipe execution, structured metrics, complete metadata/RSS and GPU/out-of-core
admission, full language/MTP quality, physical hardware, deployment/security
and independent/human release gates remain required. Rollback removes additive
interfaces and registrations; old caches/logs/manifests are never rewritten.
