# Recorded native P/V replay and non-destructive continuation

Status: **PROPOSED implementation candidate**, 2026-10-23. Extends ADR0129;
preserves ADR0120–0125. Not objective authentication or release qualification.

Add distinct TNPJ version1 recording/replay and schema-owned NativePvResumePoint
observations for the exact TNPV session. Share private bounded I/O, poisoning,
hashing and gradient-bit streaming helpers with the existing scale journal;
preserve all old TNSJ/TNSR/TNSB bytes and scale observations. Do not reinterpret a
scale resume point, evidence event or publication receipt as P/V proof.

An empty caller-owned Write+Seek destination and zero-origin session start the
writer. A recorded step stages the common complete P/V candidate, writes/flushes
the exact unweighted scale and present-weight adjoints, then commits all owners
and cursor. Numerical refusal writes nothing. Write/flush failure or unwind
poisons the writer and preserves numerical state; it cannot emit a valid finish
or snapshot. Emitted observations do not prove actual persisted bytes/history.
Generic flush is not fsync or power-loss durability; stream custody is external.

All integers are little endian. Header is magic `TNPJ\0\0\0\x01`, planID32,
exact native-P/V parent fingerprint32, full requested-update u64, owner-count u64,
then stored-scale-count u64 and present-weight-count u64 per owner. A frame is
zero-based ordinal u64, declared window-content32, per owner scale f32 bits then
present-weight f32 bits, and BLAKE3(domain
`tritium.native-pv.journal-frame.v1\0` + ordinal/window/gradient bytes). Trailer is
`TNPJEND1`, completed-u64, TNPV-length-u64, TNPV-BlobId32, and BLAKE3 of all earlier
journal bytes. Full journal BlobId includes the final checksum. For O owners,
U windows and total S scales/A present weight coordinates, exact bytes are
`176 + 16O + U*(72 + 4*(S+A))`; K-frame prefix is
`88 + 16O + K*(72 + 4*(S+A))`. No implicit weighting, coordinate rotation or dense
pruned slots are encoded. Finish requires the full schedule and actual TNPV bytes.

Require an external exact journal identity and expected checkpoint. Check all
logical caps/expected sizes before I/O and complete raw identity before numerical
buffers. Replay strict headers/frames through the same native P/V session from
actual original parents; recheck frame/final identities and exact checkpoint
including both moment sets and hard codes. Return a privately constructed replay
observation and optionally its final common state for later encoded-child binding.
Recheck observations against actual current state before later use. This proves
numerical consistency of supplied adjoints, not their objective/data/teacher origin.

The writer may emit a flushed prefix/checkpoint observation at any complete cursor,
including zero. NativePvResumePoint binds plan, cursor, prefix BlobId/length and
checkpoint BlobId/length; caller/serialized observations remain untrusted. Resume
replays exactly K frames from original parents and matches the saved TNPV bytes.
Default ExactPrefix requires the source end at K. Explicit CheckpointPrefix may
ignore a later complete/partial suffix; it grants neither suffix acceptance nor
truncation authority. Then copy/re-hash only that prefix into an empty new stream,
checking source identity/extent on all passes, flush and continue. Never append to,
truncate or overwrite original recovery evidence. Matching future inputs produce
the exact uninterrupted sealed bytes. Failures can leave only an unusable private
destination tail; caller owns cleanup. No durable resume bundle is implied.

Stream requests are bounded to8192bytes and retain only one gradient window.
Writer logical working payload is checkpoint bytes +8192; replay/continuation is
native state + native update workspace +4(S+A)+ checkpoint bytes +8192. Check
overflow and explicit journal/working ceilings before I/O or numerical allocation.
Metadata/allocator capacity, caller streams/expected checkpoint and external graph
memory are excluded. This decoded reference is not a production paged/GPU fitter.

Test deterministic actual code updates/replay and every continuation cursor over
native profiles; exact caps before I/O; corruption, forged but well-formed moments,
wrong plans/parents/windows/checkpoints; tail policies, changed sources between
passes, bounded large streams, original I/O errors, poisoning/unwind, nonempty
output preservation and unchanged old scale-journal vectors/gates. Child evidence
lifecycle/publication, packed/Python consumers, durable bundles and objective/data/
teacher custody remain subsequent work, with independent quality/security/hardware
and human activation gates unchanged. Rollback removes only additive P/V readers,
writer and point; never rewrites old artifacts or weakens publication gates.
