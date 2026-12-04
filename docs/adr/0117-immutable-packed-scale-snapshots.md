# Immutable packed scale snapshots and explicit shared payload accounting

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0109,
ADR0114 and ADR0116; not Python training, child publication or release approval.

Create CPU scale snapshots from a borrowed Arc of an existing immutable additive
DeviceBuffer and exact stored f32 scale values. Preserve codes, layout, counts,
basis and law. Validate length, finite/nonnegative values, tied derived scales,
negative zero and exact declared storage precision before reservation/allocation.
Reuse core checked-scale geometry and format precision validation; do not decode
trits to validate scales or silently narrow them. Share unchanged forward/gather/
input-adjoint arithmetic through a borrowed packed-and-scale view. Scale adjoints
continue to read the same immutable codes and geometry.

Each snapshot holds an Arc to the original root handle, including any existing
runtime admission lease, plus one new stored-precision scale buffer. Snapshots of
snapshots flatten to that root and do not retain obsolete overlays. The original
root includes its original scales; retain and report them rather than claiming
only coefficient bytes remain. Old graphs/handles preserve their original scale
versions, and dropping the caller's root does not free shared storage prematurely.

Require a TensorPayloadBudget for the new scale buffer, reserve before allocating
it and retain that reservation until the final snapshot owner drops. Parent
admission is retained if present, not created/authenticated by this primitive.
Independent budget ledgers still do not coordinate. Report shared-root bytes,
new owned scale bytes and their checked reachable sum separately. Snapshot
DeviceBuffer.len_bytes reports that reachable sum; summing several snapshots
double-counts shared roots and is not unique residency. The budget charges only
the newly owned scale bytes here, while the retained root keeps its original
lease. This is CPU-specific shared storage accounting, not physical RSS/VRAM or
a change to existing uploaded-buffer byte counts/capability reports.

Reject dense/legacy/foreign handles, wrapper byte reports inconsistent with the
backend payload, wrong scales, overflow and exhausted budgets
without source mutation, retained-root growth or leaked reservations. Check actual
Matmul/Embed/input/scale adjoints against exact reconstructed reference tensors,
old/new graph isolation, chained snapshot release, concurrent readers/creation,
admitted root lifetime and incremental budget boundaries. Allocation probes must
show snapshot creation depends on scale count, not coefficient count. Existing
inference/gradient conformance and local gates remain required. No source/model
identity, format, optimizer/checkpoint, native refinement completion or training
capability is manufactured. The alternative of mutating shared scales breaks
backward graph versions; copying packed coefficients per update defeats memory
bounds. Rollback removes this additive snapshot path, never rewrites artifacts.
