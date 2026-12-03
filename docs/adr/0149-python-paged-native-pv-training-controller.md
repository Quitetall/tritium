# Python owner-paged native P/V training and recorded recovery

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0147–0148;
not objective/source authenticity, physical-memory, quality or release acceptance.

Add a distinct explicitly capped Python/Torch owner-paged P/V training factory
and controller, preserving resident interfaces and aggregate-budget meanings.
Keep public load options in an allowlisted mapping, never binding private
paging/lifecycle arguments or silently accepting resident-only restart options.
Reuse the actual Rust CPU paged driver, immutable packed handles, common optimizer,
TNPJ/TNPB replay/recovery and common child publisher. The training shell stays
private/unpublished; no hidden resident fallback or checkpoint PyBytes/Vec.

Share one anonymous-file workspace implementation with the paged artifact
verifier. Extend its private storage seam for thread-safe lifetime accounting,
role-specific extents/I/O windows and aggregate byte/file admission. Keep verifier
two-checkpoint/ordinal semantics unchanged. Reserve each complete expected extent
before file creation, retire leases on drop, admit only a new non-overlapping
private directory, pin its identity and remove only that same empty directory.
Caller-exclusive custody is required; warnings and original errors remain visible.
Never recursively remove foreign files or a replacement directory.
Explicit close also retires owned resources when caller graph validation refuses,
preserving the original error and leaving the invalid graph closed/unadmitted.
Poisoned runtime state permits retirement only, never further training admission.

Mandatory recorded training writes current/next seek-backed checkpoints and a
gradient frame privately before journal commit, then switches the whole packed
cohort only after the actual-parent source scope succeeds. Torch owns eager
graphs and saved inputs; private f64 gradient leaves are transport, not latent
weights or torch.optim parameters. Validate revision/window/inventory/finite
gradients and convert f64 adjoints to split f32 vectors one owner at a time,
with separately admitted transfer scratch. Unused owners still run declared
decay/moments. Old graph handles remain immutable and budgeted.

Keep source-owner, numerical-owner, packed snapshots, gradient transfer, recorded
scratch/frame/journal, anonymous workspace and saved-input caps distinct. One full
owner, packed current/old graphs, caller Torch leaves/gradients, metadata, allocator/
OS cache and raw disk/I/O costs remain; logical caps are not RSS/VRAM evidence.
Recorded resume and publication must numerically replay actual original-parent
bytes and retain source/graph/alias/version guards, immutable child lineage and
false objective/quality flags. No gate/schema/format changes or advisory waiver.

Verify an exact-source installed wheel with actual public-convert parent paths,
forward/backward/step/resume/publication parity, tied/repeated/unused owners,
strict caps/types/no-clobber/overlap, source changes, failure/unwind cleanup and
closed/stale graph refusal. Preserve existing resident and artifact-audit lanes.
Within-owner/GPU/packed optimizer state and empirical release gates remain work.
Rollback removes additive interfaces without rewriting artifacts or receipts.
