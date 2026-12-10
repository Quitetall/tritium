# ADR 0181 — Qwen weight-state isolation (implementation amendment to ADR 0033)

> **Renumbered 2026-12-09.** Formerly `0033-qwen-weight-state-isolation-2026-10-09.md`.
> ADR 0033 stays with the record committed first under that number,
> [`0033-v11-full-public-release.md`](./0033-v11-full-public-release.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Date: 2026-10-09
Status: implementation contract; empirical release gates remain unproven
Parent: ADR 0033, plan 0043 refinement and plan 0051 native observations

## Problem

Runner identity currently distinguishes separately assembled models, but not
different weight states of the same mutable runner. A successful SALT scale
update leaves an existing cache/output accepted by the changed model. A
temporary projection probe also accepts parent caches and emits outputs with
the parent's identity. Those objects can silently cross weight states and
contaminate native cache observations, output-head evaluation and MTP alignment.

## Decision

A runner identity denotes one exact live weight state, not only one Rust
allocation. A successful in-place scale-update transaction assigns a new opaque
runner identity. All previously created language caches and outputs fail
provenance checks before execution, observation or output-head evaluation.
Resetting an old cache does not rebind it; callers create a fresh cache from the
updated runner. Rejected updates preserve the previous identity and state.
Even a successful numerically identical update starts a new identity epoch.

Temporary projection overrides use a distinct identity during the callback.
Parent caches/outputs cannot be used by the candidate, and candidate
caches/outputs cannot escape into the restored parent. The restoration guard
restores the exact parent identity only after restoring the original projection,
on success, returned error and panic unwind. Parent objects remain usable after
successful restoration. If restoration unexpectedly fails, parent identity is
not restored; fail closed rather than relabel altered weights as the parent.

MTP alignment retains its existing exact-runner requirement. Parent MTP graphs
cannot align candidate outputs. A permanent target mutation does not reauthorize
an earlier MTP graph or receipt. Reload an immutable scale-update child to
assemble its target and drafter together; qualification then binds that child's
actual artifact, not the parent's declared source ID. This amendment does not
add an authorization row or change a numerical tolerance.

## Migration and rollback

Ordinary inference and fresh-cache fitting retain their existing interfaces.
Code that intentionally continued a cache across changed weights must rebuild
that cache. Immutable-child loading remains the release lineage path; a load
receipt is not a qualification receipt for subsequent in-place mutations.

Rollback must keep refinement/native-reference qualification blocked where
weight-state isolation is absent. Do not substitute deterministic replay or
source declarations for exact live-state provenance.

## Verification obligations

Tests exercise successful and rejected host scale updates, unchanged stale
cache cursors on rejection, old-output/head and snapshot rejection, reset
behavior and fresh-cache success. Temporary probes test parent/candidate cache
and output separation, MTP alignment, restoration after success/error/unwind,
and invalid replacement rollback. CUDA mutation behavior still requires a
separately executed physical-backend check; host tests do not establish it.
