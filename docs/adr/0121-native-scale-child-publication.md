# Replayed single-level native children through the common no-clobber publisher

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0109,
ADR0113 and ADR0120. Not objective authentication, empirical qualification or
public release activation.

Publish one complete immutable child from one explicitly selected parent level,
only after the actual common scale session has completed and its complete TNSR
state has been numerically replayed. Recheck the private replay observation against
the current session and bind its original decoded-parent fingerprint to the exact
selected parent bytes admitted by the original parent evidence view. Factor the
existing fingerprint routine without changing its bytes/domain. Decode one parent
tensor at a time under explicit working bounds; never build a duplicate decoded
selected model merely to verify lineage.

Use the shared canonical tensor encoder, typed model writer/stager and directory
publisher. Preserve selected storage geometry/law/basis/allocation/codes and exact
unselected tensors/assets. The new schema1.1 Refined level has its own package and
recovery ancestry; it is not Direct PTQ. An unchanged child may retain the same
semantic ModelId. Selected encoding currently requires Raw transport; unsupported
combinations reject before output. Do not silently change codecs or scale bits.

Add bounded streamed companions to the common directory publication module, not
an independent filesystem transaction in the trainer. Companion metadata binds
portable leaf name, exact byte length and BlobId, with an aggregate byte cap.
The additive profile permits at most64 distinct lowercase ASCII leaf names of
length1..128, beginning alphanumeric, containing only alphanumeric/dot/underscore/
hyphen, not ending in dot, excluding model/log names and Windows device basenames.
Sources are read at their current position through8192-byte chunks, with exact
length/EOF/hash checked. Existing publication calls use no companions and retain
their successful bytes and guard/no-clobber semantics; invalid metadata can be
refused earlier. No caller pathname is extracted from model assets.

Create/sync owned log and companion files, stage and admit the complete model,
run the parent source guard, then recheck/sync retained companion handles before
the existing no-clobber model hard-link commit. Pre-commit failure removes only
owned files; unexpected injected files are never recursively removed. Existing
post-commit cleanup/directory-sync warnings remain warnings on committed output.
Caller owns exclusive parent-directory/source/spool custody; this is not an
atomic adversarial-writer snapshot, power-loss or filesystem-security qualification.
The shared staging callback admits the private typed reader read-only and extracts owned
results (such as ModelId) before commit, followed by terminal reader verification.
Do not introduce a fallible caller metadata extraction after a successful commit.
Factor that callback into the owning typed stager so old source-guard adapters
retain the same verification passes; do not add a redundant whole-output scan.
Read-only access is essential: mutable access allowed safe replacement with an
unrelated valid reader after the initial identity check. A minimal runtime red
reproduced that mismatch; compile-fail coverage now forbids replacement/borrow
escape, and the owning stager also rechecks exact emitted identity after admission.

The native profile uses fixed `checkpoint.tnsr` and `gradients.tnsj` companions.
Add schema-owned `NativeScaleReplayObserved` and registered child-span observation
`tritium.refine.scale_replay_observed` version1, binding plan ID, journal ID/length,
checkpoint ID/length and completed cursor. Existing native start/checkpoint/
completion events and their fold are unchanged. A stricter additive child view
requires one matching replay observation, original parent admission and requested
plan, then checks actual child metadata/payloads. This observation is record
consistency, not proof of backward/objective/data origin. Numerical replay is
enforced by the producer, not inferred from fabricated JSON events.

Before spool writes, admit complete logical spool payload, checkpoint and journal
companion bytes and builder working payload. Once identities/log metadata are
known, inspect the owning encoder's exact deduplicated layout and admit complete
container/manifest/directory limits before creating publication files. This reuses
the writer's planner, not conservative unknown-identity bounds or a package Vec.
Builder working admission covers checkpoint bytes plus the largest encoded/
decoded parent or encoded child tensor; metadata, allocator capacity, existing
session/graph, and shared format/sink I/O buffers have separate scope, not RSS.
Require an empty caller-owned spool and fresh correctly registered recorder;
failed private spool tails remain caller-owned cleanup, never published state.
Preserve original parent evidence without resealing it as new provenance. Record
actual compiled source identity and CPU reference producer; machine and finite
parent/child validation values remain explicit caller observations.

Tests must cover complete assets/preserved bytes and one-level scope, new package
identity, unchanged-parent and unchanged-model semantics, exact checkpoint/journal
companions, standalone typed reopen, record/sidecar swaps and corruption, original
parent mismatch, stale/partial sessions/replay, caps before writes, source/spool/
destination I/O, no-clobber and foreign-file-preserving failure cleanup. Python
recording/public refine/export, authenticated callback/data replay, native code/PV,
production packed/out-of-core state, physical/model/GPU/independent release gates
remain required. Training companions are not deployment compression evidence.
Preserved framework catalogs may still describe the original parent level. The
future refined-result loader must interpret that explicit ancestry without
rewriting assets or pretending the child is a legacy completed conversion. Typed
standalone reopen here does not establish Python/HF shell loading.
Rollback removes the additive producer/profile, never overwrites existing history.
