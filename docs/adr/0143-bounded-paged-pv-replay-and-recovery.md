# Bounded paged P/V numerical replay and prefix recovery

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0140–0142;
no model-quality, official-source, physical-memory or release qualification.

Add a paged adapter to the existing TNPJ parser and common P/V update, not a new
format or optimizer. Validate explicit caps and actual journal/prefix/checkpoint
identities, original-owner geometry/limits and every canonical frame/footer in a
bounded cheap preflight before creating numerical workspace. Recheck original
parents when initializing numerical state. Reconstruct zero-origin state
from original owners individually, decode one owner's raw adjoints at a time,
and stage each full next TNPV privately. Accept no next frame state until its
checksum passes. Before returning a complete replay capability, require exact
expected checkpoint identity/length, all header/count/window/frame/footer/source
checks, rechecked original inputs and actual traversal hashes. A finite resealed
checkpoint is not numerical replay. No full gradient window, journal or serialized
checkpoint is buffered in RAM.

Prefix recovery replays every admitted earlier update and reproduces the exact
saved NativePvResumePoint. Preserve ExactPrefix and CheckpointPrefix: the former
refuses any tail, the latter preserves the unparsed suffix without truncating or
rewriting it. Only after exact numerical reconstruction may the admitted prefix
copy into an empty new journal through bounded transfer, with actual copied-byte
hash and fresh source/expected-checkpoint checks. Return the live paged writer
bound to the reconstructed checkpoint. Never reinterpret a saved point or checksum
as a replay capability and never append directly to original recovery evidence.

Keep the existing complete VerifiedNativePvReplay type for exact complete replay,
with a fresh paged-state check; partial prefix recovery returns only reconstructed
state and a continuing writer, not a complete-schedule proof. Use caller-supplied
private checkpoint streams, with old replay workspace dropped after replacement.
Named files remain caller-owned: budget/retire obsolete owned workspaces or use
anonymous storage. Never remove original parents, expected checkpoints or journals.
Caps separately cover admitted journal/prefix bytes and16384bytes additional I/O
scratch; owner numerical/source payload, metadata, arbitrary buffers, allocator
slack, OS cache and physical RSS remain separate. Disk state/journals are not
compressed by this adapter.

Test resident/paged complete and every-prefix parity, actual file-backed replay,
source-scoped original packages, bounded8192byte I/O and allocation behavior,
resealed forged moments, changed original parents, corruption/order/count errors,
strict caps/tails, read/seek/write/flush failures, mutation during traversal/copy,
source preservation and continued byte-identical recording. Paged bundles and
deployed-child verification/publication, Python/runtime integration, within-owner/
GPU state and independent gates remain work, not waived conditions. Rollback
removes adapters without changing frozen bytes, original evidence or gates.
