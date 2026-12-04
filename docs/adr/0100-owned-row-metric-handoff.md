# Owned row metric handoff

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends ADR0094–0095
without changing metric, recipe, fit-profile, wire or evidence meanings.
Implemented in product commit `b74b76d125a88e0969398fe41af9b79f24dcb55a`;
local verification is recorded in `checkpoints/metric-ownership-20261014.md`.
Implementation does not imply ADR acceptance or empirical release clearance.

Move completed one-shot numerical buffers through the common row controller
instead of copying each full matrix at every seam. Add an internal RowMetricSource
interface with actual K-FAC and owner-window adapters. Reusable input-only/full
K-FAC statistics can be borrowed; completed output-row K-FAC and owner metrics
transfer their owned values. Explicitly grouped K-FAC retains its assembled
matrix. All adapters use the same direct fitter and output installation.

The direct controller accepts borrowed or owned metric storage internally.
Identity-basis fitting borrows original weights and unchanged metric values.
Basis transformations create mutable storage only when the caller's values are
borrowed; an owned one-shot metric is transformed in place. Retain the existing
basis order, law/scale rounding, solver/profile selection and validation. Public
borrowed inputs must remain unchanged. No independent-group approximation,
precision change or identity fallback is introduced.

Add consuming finalization for the private owner Gram reducer. Share canonical
segment folding and normalization with reusable diagnostic finalization. Move
the first canonical segment's values, preserve the original leading +0 and
finite addition order, normalize in place, then add owner damping in place.
Observe the completed source-basis metric identity before handing its storage
to the fitter. Keep public reusable finish non-mutating, transactional sample
updates unchanged and every existing v1 admission bound unchanged.

Validate reusable/consuming bytes, traces, signed zero, extreme f64 values,
zero-weight errors, shard/chunk behavior, every existing direct/calibrated/owner
profile and basis, whole-model replay and prior installed-wheel parity. A
counting allocator measures exact full-matrix-sized live requests in a declared
runtime fixture; it does not measure source/cache/metadata/solver/process RSS.

This ownership seam is a prerequisite for structured/lazy and out-of-core
providers, not their completion. Owner v1 still constructs a full D*D metric,
and transactional reduction may retain multiple segment matrices with multiple
windows. Full profiles, GPU/out-of-core, complete measured memory, Qwen quality
and all independent ADR0033 release gates remain required. Rollback restores
buffer copies without rewriting published data or changing numerical identities.
