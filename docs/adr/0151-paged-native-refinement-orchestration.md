# Explicit owner-paged P/V refinement through the common orchestration

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0149–0150.
Candidate product ec9fb2a5 implements the configuration/common orchestration;
final installed-wheel/full-lane verification is in progress. Not human acceptance or empirical
release approval.

Add a distinct frozen NativePvPagedRefinementConfig accepted by the existing
refine interface for AlternatingPv plans. Keep NativeRefinementConfig and its
resident limit meanings unchanged. Reuse the common teacher/data/loss/held-out
orchestration and the actual Rust paged trainer, rather than adding a second
training loop, optimizer, journal, recovery format or child publisher. Explicit
storage selection avoids silently turning an aggregate resident cap into an
owner cap, while giving callers the existing refinement workflow.

The paged configuration requires NativePvPagedTrainingLimits and
NativePvPagedGradientLimits: bounded pending gradient capture is mandatory,
not an optional fallback to all-owner Torch gradients. Keep load/packed snapshot,
saved input, owner read/resident/transfer, recording, anonymous workspace,
gradient window, data/loss and publication scopes separate and frozen. Its
training mapping excludes the resident-only max_parent_bytes field; reject
unknown fields and private factory controls before loading or creating output.
Use a new private child of the caller's existing work_dir for the anonymous
workspace; Rust owns admission and same-directory-only retirement. Preserve
foreign files/replacement directories and report cleanup warnings.

Reuse source catalog/teacher checks and mode restoration, exact typed window
identities, stream completeness, resume-prefix checks, declared cursor callbacks,
masked KD, before/after held-out predecessor retention, actual-parent replay,
immutable single-level child publication and all graph/version guards. Accept
only NativePvPagedResumeBundle in this mode; never materialize a resident raw
checkpoint to bridge it. Pending observations remain outside resume bundles.
Objective/quality flags remain false and lineage remains immediate-parent-only.

## Existing paged publication resource contract

Product 87e8ec6a already has a NativePvPagedTrainer.publish override and a
private Rust Limits type with deny_unknown_fields. Both require exactly the
seven applied publication fields: max_spool_bytes,
max_working_bytes, max_evidence_bytes, max_companion_bytes, max_package_bytes,
max_manifest_bytes and max_directory_bytes. The paged test helper already supplies
this mapping. Parent-owner/replay/journal limits come from the frozen training
controller; the resident ten-field mapping is a different existing interface.
The new configuration must reuse these distinct fieldsets, not copy the resident
mapping into paged publication. No publication-interface migration is required.

## Verification and limits

Verify the installed exact-source wheel through public convert/refine/load:
actual multi-owner and tied-use P/V updates, resident/paged recorded parity where
accumulation agrees, zero/intermediate/final recorded restart, streamed callbacks,
publication/reload, all applied resource caps and wrong types/fields/recipes/
bundle kinds, teacher/data/source mutations, held-out refusal and owned-only
cleanup. Include a case whose aggregate numerical state exceeds its owner cap
while each owner fits, so a resident fallback cannot masquerade as paging.
Preserve existing resident, low-level paged and artifact-verifier lanes, including
strict public publication fieldset refusal and actual seven-field publication.

Dense teacher, activations/logits, retained validation, whole packed images and
old graph snapshots, one complete numerical owner, raw checkpoint/journal and
gradient-window disk/I/O, allocator and OS costs remain. No whole-model
out-of-core, within-owner/GPU, physical memory, Qwen quality/speed or SOTA claim.
Rollback removes the additive configuration without changing the existing
publication fieldsets or rewriting artifacts, bundles or receipts.
