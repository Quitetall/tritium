# Owner-paged native P/V child publication through the common commit path

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0145;
not objective/source-authenticity, quality, physical-memory or release acceptance.

Separate publication preparation from the existing common evidence/companion/
filesystem transaction. Resident and paged preparation share canonical owner
encoding, preserved tensor/asset spooling and the same evidence emission, receipt
fold, companion copying, fsync/no-clobber commit and postcommit warnings. Paged
preparation visits actual original-package owners and current TNPV state inside
first-party source scopes, returning only private spool metadata after terminal
verification. No second publisher format or alternate numerical recipe.

Stream the actual checkpoint and journal companions, not a checkpoint Vec. Share
private read/seek loans so the precommit guard can freshly verify retained
companion identities after copying, alongside the original parent. Extend
NativeScaleChildGuardError (and its P/V alias) with Companion(io::Error): original
I/O is preserved; exact-identity/length refusals use InvalidData. Callers matching
the enum must handle the new variant: exhaustive Rust matches require migration
on this pre-release surface. Existing variant payloads and encoded bytes remain
unchanged; no schema, wire or evidence-family revision or advisory waiver.

Expose distinct paged publication limits/size observations rather than changing
resident checkpoint-inclusive memory semantics. Bound one encoded owner plus
fixed publisher I/O separately from original-source loading and current numerical
owner state; retain aggregate plan/disk/companion/evidence/receiving caps. Metadata,
caller stream buffers, allocator/OS caches and physical RSS/VRAM remain separate.
One complete numerical owner and one encoded owner still must fit. Raw checkpoint,
journal and spool disk must be budgeted. Retire only obsolete owned workspaces.

Test resident/paged artifact/evidence/companion parity, original source preservation,
all native raw profiles and recorded PTQ/refined-parent inputs, actual file-backed
publication and bounded allocation behavior, caps before output, forged/stale
state, copy/flush/read/seek failures, precommit source mutation, no-clobber and
owned-only cleanup. Never report failure after a successful commit; preserve
explicit warnings. Python/runtime integration, within-owner/GPU state and all
real-model/physical/independent release gates remain work. Rollback removes paged
adapters without rewriting existing artifacts, evidence or frozen release gates.
