# Immutable complete packed-weight snapshots for native P/V

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0117,
ADR0118, ADR0129 and ADR0133; not full training or release qualification.

Add an explicit CPU snapshot operation accepting an immutable additive parent,
a complete checked decoded hard candidate and a logical payload budget. Freeze
the exact layout, law/precision, codec, transport, basis, plane maximum and actual
per-tile counts. Permit code and exact stored-scale values to change. Reject
foreign/dense/legacy/misreported handles and changed original roots of scale
snapshots. This is numerical geometry compatibility, not parent/source identity,
objective authentication, permission to overwrite a model or a refinement receipt.

A code change cannot use ADR0117's scale-only overlay. Reuse the existing packed
CPU uploader after complete canonical candidate preflight. Reserve the full
declared packed payload, including stored scales, counts, compact row index and
plane starts, before allocating it. Retain a non-cloneable reservation with the
new owning handle until its final Arc drops. DeviceBuffer.len_bytes is exactly
that new owned payload and budget charge; there are no shared parent bytes.
Metadata/allocator capacity, caller decoded candidate, optimizer state and graph
scratch remain excluded. Independent budgets do not coordinate; no physical
memory or production Qwen fitting claim is implied.

The resulting packed root does not retain the old parent, scale overlay or any
earlier code snapshot. Old graphs keep their old Arcs and original admission
leases; new scale overlays retain only the new packed root and its lease.
Combinations of scale and complete snapshots must compose through existing
DeviceBuffer ownership/downcast semantics without adding another inference or
gradient implementation. Every failure drops private new storage/reservations
and preserves old versions. No model-wide commit, optimizer/journal transaction,
backend training capability, checkpoint or wire change is introduced here.

Verify exact inference, gather and input/scale/present-weight adjoints against
the shared references across codecs/laws/bases/compact and pruned geometry,
direct/streamed roots and alternating full/scale snapshot chains. Check explicit
code movement, parent release, admitted lease lifetime, concurrent cap races,
late geometry/symbol/precision refusal, exact caps and allocator-request probes
showing packed-only ownership with no decoded shadow. Rejected alternatives are
mutating shared codes (breaks old backward graphs), retaining full parent chains
(unbounded residency), or always expanding a dense master (defeats packed use).
Next work must bind these snapshots to atomic P/V candidates and recorded
consumer updates, then the Python controller and durable recovery. Rollback
removes this additive operation without rewriting artifacts or prior gates.
