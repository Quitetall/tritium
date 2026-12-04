# Owner-paged native P/V deployed-child verification

Status: **PROPOSED implementation candidate**, 2026-10-23. Extends ADR0140–0144;
not objective/source-authenticity, quality, physical-memory or release acceptance.

Add a read-only owner visitor to the existing paged TNPV implementation and share
its traversal with strict reopen. Materialize one original/current owner at a
time through the common checkpoint parser; retain original-parent fingerprint,
owner ordering, ledger/caps, actual traversed-body hash and terminal checkpoint
identity checks. Return staged callback results only after complete verification;
late error/unwind drops them. Callback effects remain private/caller-owned, not
publication authority, and arbitrary returned resources have separate budgets.

Add a bounded deployed-child verifier over actual parent/evidence, child/log,
complete TNPJ and seek-backed expected TNPV. Preflight the selected encoded-owner
cap before factory/owner allocation, use first-party scoped original-package
loading for numerical replay and owner visiting, and reuse the existing canonical
owner encoder/child-byte check. Retain one encoded owner at a time, separately
capped from numerical/source/replay/metadata/allocator/OS-cache memory. Preserve
resident limits/behavior; do not label this within-owner paging or physical RSS.

Only exact original-parent numerical replay plus deployed encoded-owner equality
and fresh parent/child/checkpoint/journal/workspace checks may create the existing
VerifiedNativePvChild. No alternate proof family or direct promotion of a bundle,
point, checksum, record-consistent forged child or resealed finite moments. Preserve
original factory/source/I/O errors and source bytes. Factory workspaces are private
and caller-owned; named paths require retirement or anonymous storage.

Test actual recorded PTQ parents and native law/codec/basis/allocation profiles,
resident/paged proof parity, forged deployed bytes and moments, wrong originals,
strict caps, source/visitor/factory failures and drift, resource drops, bounded I/O
and file-backed allocation behavior. Owner-wise publication/streamed companions,
Python/runtime wiring, within-owner/GPU state and all empirical release gates
remain work. Rollback removes adapters without rewriting evidence or formats.
