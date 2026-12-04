# Streamed native scale journals and exact numerical replay

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0113,
ADR0114 and ADR0119. Not objective authentication, publication or release approval.

Before a native child publisher can use a final checkpoint, reproduce that exact
checkpoint through the common optimizer from the admitted original parents and
ordered stored-scale gradients. Do not infer execution from a valid checkpoint
checksum, caller JSON or a completion event. Add an optional Rust-owned streamed
journal profile to the common native scale session. Existing unrecorded steps,
TNSR checkpoints and inference remain unchanged.

A writer starts only at cursor zero on an empty caller-owned Write+Seek stream.
It binds the exact plan and existing parent-state fingerprint. The recorded step
uses the existing transactional stager: only after numerical admission, write and
flush the exact unweighted f32 owner gradients before committing scales/moments/
cursor. An I/O error preserves session state and poisons that writer; its partial
stream must never finish as a complete journal. Generic flush is not fsync or
power-loss durability. Source/path custody and cleanup remain caller-owned.

The optional packed CPU driver stages all next handles before journal I/O, then
commits common state and the complete handle set together. Snapshot refusal
writes nothing; journal failure drops staged handles and preserves old state.
Use the same snapshot stager for ordinary and recorded steps, not a second update
algorithm. Python recording and partial-journal continuation remain separate work.

Finish requires every declared update and binds the actual TNSR bytes. The caller
retains the returned exact journal BlobId. Replay requires that external identity,
the frozen plan, original parents and exact expected checkpoint bytes. Check
source length and full identity before numerical allocation/update; then replay
ordered frames through the same session, verify every frame checksum and terminal
identity, and compare complete checkpoint bytes (including moments) bit-for-bit.
Return a privately constructed numerical-replay observation, not a release or
source/objective authentication capability. Recheck it against the actual current
session before a later publisher can consume it. No child publisher is enabled by
this module alone.

All integers below are little endian. The new journal profile is:

- Header: magic `TNSJ\0\0\0\x01` (8 bytes), plan ID32, existing exact parent-state
  fingerprint32, requested-update-count u64, owner-count u64, and one u64 stored
  scale count per canonical owner in plan order.
- Each frame: zero-based update ordinal u64, exact declared window content32,
  every owner's unweighted stored-scale gradients as f32 bits in that same order,
  then BLAKE3 of domain `tritium.native-scale.journal-frame.v1\0` followed by this
  frame's ordinal/window/gradient bytes. No names, implicit weighting or dense
  weight gradients are substituted.
- Trailer: magic `TNSJEND1` (8 bytes), completed updates u64, exact checkpoint
  length u64, checkpoint BlobId32, then BLAKE3 of all preceding journal bytes.
  The journal BlobId is BLAKE3 of the entire stream including that final checksum.

For O owners, S stored scales and U requested updates, exact bytes are
`176 + 8*O + U*(72 + 4*S)`. Check overflow and explicit journal/work limits before
I/O or gradient/moment/checkpoint buffers. Stream in fixed 8192-byte chunks rather
than retaining all windows; caller streams, metadata, allocator capacity, supplied
expected checkpoint and external model/graph memory are excluded from the logical
ledger. Replay working payload includes reference state, common update workspace,
one window of f32 gradients, one serialized checkpoint and fixed I/O scratch.
The writer admits one serialized checkpoint plus fixed scratch. This still uses
the decoded reference session, not production packed/out-of-core optimizer state.
Expose this exact stream and logical writer/replay buffer forecast read-only,
without stream I/O, so callers can admit disk and working bytes before recording.

This v1 recording profile starts from zero; appending a resumed partial journal is
not admitted. A full recorded run can be replayed and its exact checkpoint resumed
through the unchanged TNSR interface. Data/objective/teacher identities remain
declarations; actual backward/callback and independent quality/performance gates
remain separate. Test corruption, swapped identities/parents/plans/windows,
truncation/trailing bytes, forged final moments, exact limits, failed-step retry,
partial I/O poisoning and all admitted scale/codec/basis/allocation profiles.
Rollback removes this additive journal profile, never rewrites existing evidence.
