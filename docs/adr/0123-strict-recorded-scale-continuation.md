# Strict recorded scale continuation into a new owned journal

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0120–0122;
not original-source/objective authentication or empirical/release qualification.

Resume recorded refinement by reproducing the recorded prefix from exact original
parents and matching the complete saved TNSR checkpoint, including moments. Never
append an arbitrary checkpoint to an unrelated journal, trust its checksum alone,
silently switch to unrecorded updates, or truncate/overwrite recovery evidence.

Add schema-owned NativeScaleResumePoint observations: exact native plan ID,
completed-update cursor, journal-prefix BlobId/length and checkpoint BlobId/length.
The writer can produce checkpoint bytes and this binding only at a nonpoisoned
matching session cursor after flush. It is an emitted-byte observation, not proof
of numerical history or fsync/power-loss durability. Caller persistence and source
custody remain explicit; serialized caller observations are untrusted on recovery.

The existing TNSJ v1 bytes and TNSR identities stay unchanged. For O owners,
S scales and K completed updates, exact prefix bytes are
`88 + 8*O + K*(72 + 4*S)`, excluding the final journal trailer. Require K within
the frozen schedule, exact observed lengths/hashes, and existing full-stream and
replay working caps before I/O or optimizer allocation. Sparse checkpoints do not
require whole-journal rescans during recording: prefix hashing is incremental.

Default ExactPrefix mode requires the source to end at that boundary. Explicit
CheckpointPrefix mode permits a later complete or partial suffix but admits and
copies only the bound prefix, leaving the entire source untouched. This is an
explicit branch from a chosen resume point, not acceptance of that suffix or
permission to erase it. Both modes reject a source shorter than the boundary.

Check full prefix identity before optimizer allocation, then reuse the same strict
header/frame parser and common optimizer as complete replay for exactly K steps.
Require byte-identical checkpoint state. Only then copy/re-hash the admitted
prefix in8192-byte chunks into an empty new caller-owned Write+Seek destination,
flush and return replayed state plus a continued writer. Refuse nonempty outputs;
source mutation or I/O failure yields no usable writer and may leave only a
caller-owned incomplete destination tail. Do not mutate the original source or
construct a duplicate coefficient model. The final continued/sealed journal must
be byte-identical to uninterrupted execution when remaining inputs match.

Test every resume cursor including zero/completion,multiple owners,all admitted
reference profiles,exact limits before I/O,wrong plans/parents/prefix/checkpoint,
validly resealed forged moments,frame corruption,truncation/trailing policies,
source changes between passes,original read/seek/write/flush failures,nonempty
output preservation,and packed CPU rebinding/old-graph isolation. Common numerical
continuation is the first implementation slice; durable resume bundle publication
and Python controller continuation remain explicit subsequent integration work.
Existing unrecorded checkpoints,full journal readers and public refinement gates
are unchanged. Rollback rejects only the additive resume interface/observations,
never rewrites old artifacts or marks incomplete work complete.
