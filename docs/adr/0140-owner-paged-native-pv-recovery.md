# Owner-paged native P/V recovery with unchanged TNPV state

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0129,
ADR0135–0139. Local numerical/storage adapter, not model or release qualification.

Keep the committed TNPV v1 checkpoint seek-backed and materialize one owner at a
time. Initialize and strictly reopen using an ordered original-parent provider;
derive the same aggregate original-parent fingerprint and exact plan identity as
the resident engine. Do not split the request into synthetic one-owner plans.
Factor the actual owner admission, scale/code candidate update and checkpoint
owner codec so resident and paged paths share them. No second optimizer/projector,
new numerical recipe, checkpoint family, or f16 conversion bridge is introduced.

One update reads the old owner, obtains its separate unweighted scale/weight
adjoints, uses the common candidate update at the global window/cursor, writes
the candidate to an empty private destination, and optionally stages one owned
runtime resource. Return the new session and resources only after every owner,
original-parent inventory, old input digest, complete output length/checksum and
flush succeeds. Late provider/numerical/staging/I/O error or unwind leaves the
old session/cursor/checkpoint unchanged and drops private returned resources.
Callback side effects and partial destination bytes belong to the caller; no
filesystem publication, fsync durability or model-wide graph attestation is
inferred. Nonempty destination streams refuse before writes. Check old bytes
before and after traversal to detect source drift; generic caller-owned streams
and concurrent mutation are not filesystem custody capabilities.

Retain no owner payloads between calls. Original layout/allocation comes from
the parent provider each traversal, not an all-owner decoded cache. One owner's
moments, codes, proposal and gradients still reside together. Keep existing
plan caps on aggregate logical state/workspace/checkpoint bytes and add an
explicit owner-resident payload cap of max_owner(state+workspace+4(S+A)+16384).
Include returned adjoint arrays, but exclude provider internals, stream buffers, arbitrary staged
resources, plan/statistic metadata, allocator slack and kernel/page cache. This
is not a physical RSS bound or arbitrary-sized within-owner paging. Chunked
checkpoint I/O is at most8192bytes per read/write request.
Use file-backed storage for the out-of-core path; memory-backed fixture streams
retain all encoded checkpoint bytes outside this limit. The resident codec uses
the same implementation with four-byte chunks, not extra model-sized scratch.

Test exact TNPV bytes/statistics against the resident engine across profiles and
all cursors, actual seek-backed file initialize/reopen/update, bounded I/O,
unchanged-parent binding, empty/pruned owners, strict caps before engine payload
allocation, nonempty/truncated/corrupt/substituted sources, late owner/gradient/
stager/write/flush/read failure and unwind, and resource drop. Measure retained
and peak live allocations with multiple large owners; do not relabel cumulative
allocations or total on-disk moments as resident memory. Existing journal replay
must accept identical output checkpoints. Paged journal recording, source-package
and packed runtime/Python wiring, within-owner moment/gradient paging and GPU
execution remain follow-up work; no campaign or public gate is greened here.

Rejected alternatives: mmap an entire all-owner reference session and call it
bounded; rewrite per-owner plans/identities; keep all decoded parents in closures;
commit owners incrementally; invent a parallel wire format; or omit code moments
to make the memory claim smaller. Rollback removes the adapter, leaving all
standard TNPV state, parent artifacts, recorded evidence and release gates intact.
