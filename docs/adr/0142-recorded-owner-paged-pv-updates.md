# Recorded owner-paged P/V updates with the existing TNPJ wire

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0140–0141;
numerical/recording infrastructure, not model quality, source attestation or release.

Retain only small per-owner scale/present-weight counts beside the seek-backed
TNPV state. Use the existing journal header, frame encoder and footer for a
paged writer adapter, not a second format. Initialize only from a freshly checked
zero-origin paged checkpoint. Bind each live writer cursor to the exact current
checkpoint identity, not merely plan/parent/update count. Snapshot emits the
existing NativePvResumePoint without buffering a complete checkpoint; finish
emits the same journal bytes and summary as resident recording.

Stage raw unweighted owner adjoints into a new empty caller-owned seekable frame
spool while the common numerical core stages a complete next TNPV and owned
runtime resources. No full gradient window, journal or serialized checkpoint is
retained in RAM. Keep the staged update opaque and single-use. Return it through
the original-parent source scope so fresh terminal source verification precedes
live journal effects. Commit checks the original and next checkpoint bytes,
writer binding/position and staged frame identity before writing; hash the exact
transferred bytes and recheck the spool. Any refused source/candidate/frame before
append writes nothing to the journal. Any read/write/flush/seek failure or unwind
after append begins poisons the live writer, drops new resources and exposes no
next state. Old checkpoint bytes/cursor remain intact; partial destinations/tails
and external callback effects remain caller owned. Flush is not fsync durability.

Keep explicit complete-journal and one-frame disk caps. Recording-only fixed
working scratch is16384bytes; numerical/source residency and arbitrary stream,
metadata, allocator, graph and staged-resource memory have their separate limits.
Complete old/new TNPV and raw gradient journal disk remain substantial. Tests must
prove byte-for-byte resident/paged journal, point, checkpoint and summary parity;
standard original-parent numerical replay; actual source scopes and files;
source refusal before append; strict caps/order/state/position; late I/O and
unwind poisoning; old-state/resource isolation; bounded8192byte stream calls
and no full-gradient or checkpoint allocation during recording operations.

Do not call a byte-consistent snapshot numerical replay or a deployable child.
Paged prefix recovery/replay and child verification/publication remain required,
as do Python/runtime control, within-owner/GPU state and all independent gates.
The standard resident replayer remains a conformance oracle, not the claimed
bounded large-model recovery path. Rejected alternatives are live partial-owner
commits, synthetic one-owner plans, reweighted journal gradients, buffering a
whole window, or advancing live recording inside an unverified source scope.
Rollback removes these adapters and leaves existing bytes/receipts/gates intact.
