# Streamed paged P/V recovery bundles

Status: **PROPOSED implementation candidate**, 2026-10-23. Extends ADR0143;
not release, source, physical-memory or quality acceptance.

Keep the existing TNPB bytes, strict manifest, source checks, prefix poisoning,
new-directory fsync/no-clobber publication and numerical replay. Add a private
streamed-checkpoint adapter to the common bundle transport instead of duplicating
the format or silently weakening resident memory caps. The paged public interface
has distinct limits: manifest bytes plus 8192-byte transport scratch, with actual
checkpoint and total bundle bytes independently capped; replay/owner/provider/
metadata/allocator/OS-cache memory remains separately bounded. Resident limits
retain their checkpoint-inclusive meaning.

Saving reads the actual verified paged checkpoint in bounded blocks, binds its
identity to the live writer, hashes transferred bytes, rechecks current state
after output effects, and returns no false bundle on drift. Source uncertainty
or unwind poisons the live writer; a destination-only refusal may permit retry
after source/cursor restoration and fresh verification. Opening retains only
bounded metadata and byte regions, not a checkpoint Vec. Recover via independent
bounded checkpoint/prefix views over one retained source, with numerical replay
from actual original owners and a fresh whole-bundle check before returning the
continuing state/writer. No extracted checkpoint/prefix files or destructive tail
truncation. A byte-consistent bundle remains untrusted recovery input, not proof.

The shared transport freshly traverses the live prefix after copy/footer/flush,
reopen and precommit source checks. This also strengthens resident source guards:
hashing copied bytes alone misses a source changed just after its final read.
Preserve the original error, restoration and poisoning rules; this is not new
format admission or permission to rewrite prior evidence.

Test exact resident/paged bytes at every cursor and native profile, all-source
removal recovery from a published bundle, strict caps/families/manifests, forged
resealed moments, partial I/O and source mutations, no-clobber/owned-only cleanup,
continued journal parity and real file-backed bounded allocation behavior. Keep
existing scale/PV resident tests and golden bytes green. Deployed-child publication,
within-owner/GPU state, Python/runtime wiring and independent release gates remain
work. Rollback removes adapters without rewriting saved evidence or formats.
