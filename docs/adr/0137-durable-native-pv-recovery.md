# Durable P/V recovery through shared bundle transport

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0124–0125,
ADR0130 and ADR0136; not source/objective, physical durability or release approval.

Add strict schema-owned NativePvResumeManifest (full plan plus NativePvResumePoint)
and distinct TNPB version1 bundles containing manifest JSON, exact TNPV checkpoint
and complete TNPJ prefix. Wire framing is eight-byte `TNPB\0\0\0\x01`, three
little-endian u64 region lengths, those regions and BLAKE3 of the preceding body;
full BlobId includes the checksum. Exact bytes are64+M+C+P, working payload is
M+C+8192. Publish `resume.tnpb` via exclusive `.pending.tnpb`, fsync and no-clobber
hard-link commit. No automatic cadence, old-bundle deletion or compressed prefix.

Extract one private transport/staging/publication implementation for scale and
P/V. Preserve every valid TNSB/TNSR/TNSJ byte and public scale interface. Concrete
readers expose their actual typed manifests and invoke their own existing strict
replayers, never another optimizer. Expected magic and actual manifest recipe
must agree: scale readers require ScaleOnly and P/V readers AlternatingPv.
Reject previously byte-consistent but wrong-family scale manifests; do not accept
them as recovery proof. Share payload limits/error plumbing, keeping existing
scale Journal failures and new PvJournal failures distinct and preserving causes.

Preflight exact caps before output creation and serialized allocation, verify raw
identity before metadata/checkpoint buffers, then recheck second-pass binding.
Never retain/extract a full prefix Vec/file. Stream at most8192bytes, re-hash the
actual live prefix and restore its append cursor. Destination-only failures allow
retry after verified cursor restoration; source read/hash/position uncertainty
and unwinding prefix I/O poison the writer. Remove only owned precommit files;
postcommit cleanup/directory sync failures are warnings, not a failed commit.

Recovery rechecks the retained bundle then calls the actual P/V prefix replayer
with original parents, exact TNPV bytes and a new empty journal. It reproduces hard
codes and both moment sets before returning current state. Checksum/open alone
is byte consistency, not numerical, objective/data/teacher or quality approval.
Pending gradients, graphs/RNG/data-loader and arbitrary Python state are not saved.

Expose a frozen NativePvResumeBundle descriptor and native_pv_training save/resume
using these common functions. Require explicit original parent/level, exact plan,
actual bundle ID and fresh recording work; never accept a scale bundle or silently
fall back to unrecorded updates. Decode original parents once with retained
checkpoint bytes admitted, materialize replayed-current packed roots under budget,
then strict-bind the existing CPU P/V controller. Saved bundles outlive old work;
published completed children still pass actual-parent full-journal replay.

Test all cursors and exact uninterrupted continuation, scale byte goldens, every
byte/truncation/tail, forged-but-resealed moments, mixed families, caps before I/O,
bounded streams, retry/poison/unwind, no-clobber/foreign-file preservation and
installed Torch/HF backward/save/close/reopen/resume/publish. Retain independent
model-quality, physical-byte/performance/security/hardware/second-machine and
human activation gates. Teacher/data P/V facade remains subsequent work. Rollback
removes additive P/V readers/adapters without rewriting prior recovery evidence.
