# Durable native scale resume bundles without rewriting recovery sources

Status: **PROPOSED implementation candidate**, 2026-10-22. Extends ADR0123;
not source/objective authentication, physical durability qualification or release
approval. One explicitly selected parent quality level per immutable child stays.

Persist a complete recorded resume point as one versioned TNSB v1 file, rather
than a mutable manifest pointing at a live journal or three separately committed
files. The bundle contains the exact frozen native plan, emitted resume-point
observations, complete TNSR checkpoint and exact complete TNSJ prefix. Recovery
must not depend on retaining the old recording work directory, nor mutate it.
The original model/parent tensors remain external and required for replay.
Each explicit save copies its whole prefix: accept the bounded disk cost for
self-contained recovery, not incremental/compressed storage. No automatic
cadence or old-bundle deletion is authorized by this interface.

Wire bytes: eight-byte `TNSB\0\0\0\x01` magic, then three little-endian u64 lengths
(UTF-8 JSON manifest, checkpoint, journal prefix), then those three byte regions,
then BLAKE3 of every preceding byte. Full bundle BlobId includes that checksum.
Exact total is `64 + M + C + P`. The schema-owned strict manifest contains the
frozen NativeRefinementPlan and NativeScaleResumePoint. This is a distinct
training-recovery format, not a deployable .trit model, receipt or qualification.

Admit positive bundle/manifest/checkpoint/logical-working limits before output
creation; bound serialized metadata by a counting pass before its allocation.
Working payload is M+C+8192, excluding existing session/model, metadata heap,
caller streams, allocator/page cache and process RSS. Never retain a prefix-sized
Vec. Publishing snapshots the nonpoisoned matching writer, copies/re-hashes only
its bound prefix in8192-byte chunks, and restores the live journal append cursor
on success and failure. Source read/hash/position uncertainty poisons the writer;
a destination-only failure with a correctly restored source permits retry.
An unwinding stream during prefix copying leaves the live writer poisoned too.

Stage into an empty caller-owned Read+Write+Seek stream, flush and reopen through
the same bounded bundle reader before returning. Reader checks exact total and
caps, full expected BlobId and body checksum before JSON/checkpoint allocation,
then rechecks actual second-pass bytes, strict manifest/request ID/cursor and
checkpoint/prefix IDs/lengths. Retain read-only parsed metadata and actual source,
not caller-replaceable admission results. Byte-consistent opening is unqualified:
maliciously resealed numerical history must still fail actual-parent recovery.

The directory publisher creates a new directory, exclusively creates
`.pending.tnsb`, stages and fsyncs it, then hard-links `resume.tnsb` without
replacement as the commit point. Before commit failures remove only owned files;
never recursively remove unexpected/foreign files. After commit, pending cleanup
or directory/parent-directory sync failures are explicit warnings, never a false failed commit.
Filesystem hard-link/sync support is required; do not silently replace with
overwrite/rename behavior. No crash/power-loss/security qualification inferred.

Recovery consumes the retained reader, verifies its source again, and supplies a
bounded seek/read view of the prefix directly to ADR0123 strict continuation.
It never extracts a second prefix file or implements another optimizer/parser.
Actual original parents, exact checkpoint reproduction and a new empty output
remain mandatory. Python controller save/resume integration is subsequent work;
existing unrecorded resume and full-journal/child formats remain unchanged.

Test all cursors, real file save/close/reopen without old recording work, exact
final journal/state parity, multiple owners, corruption/truncation/tails,
resealed malformed manifests and forged moments, caps before output/source I/O,
bounded chunks, live-journal continuation/retry/poison, source mutation, original
I/O errors and no-clobber/owned-only cleanup. Independent quality/performance,
physical memory, hosted CI/security/second-machine and human activation stay open.
Rollback rejects only this additive format; never erase old bundles/history.
