# abi3 owner-paged native P/V artifact verification

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0145–0146;
not model quality, physical-memory, source authenticity or release acceptance.

Expose NativePvPagedVerificationLimits and a distinct
NativeModelRefinement.verify_paged_with_parent(parent, workspace_dir, limits=...)
method. Keep the resident method and its checkpoint/aggregate-memory caps unchanged.
Use actual retained descriptor/parent inputs, seek-backed checkpoint/journal and
the existing Rust paged verifier; no checkpoint PyBytes/Vec or all-parent decoded
cache. Preserve original numerical scope, immediate-parent-only lineage and false
objective/quality qualification flags. Reject ScaleOnly instead of a hidden fallback.

Require explicit source-owner, numerical-owner, encoded-owner, replay-scratch and
workspace byte caps. Create a new private workspace outside both source artifacts;
never reuse, overwrite or recursively delete a directory. Reuse locked tempfile
unnamed/delete-on-close files so each obsolete checkpoint retires with its handle.
Reserve full expected checkpoint lengths before creation, enforce write extent and
8192-byte I/O, admit at most current+next checkpoint residency and report logical
peak reservations, not physical disk/RAM. Budget actual filesystem space separately.

Pin workspace directory identity, reject replacements and preserve unexpected
files. Cleanup removes only the same empty owned directory; successful numerical
verification with cleanup caveats returns explicit warnings, never fabricated
failure/quality approval. Failed verification returns no capability and retains
the original error; cleanup caveats remain visible. Require caller-exclusive
filesystem custody: handle identity checks are not adversarial-writer or Windows/
filesystem/security qualification.

Test real current-source installed abi3 wheel, resident/paged audit parity, actual
recorded parents/refined-parent rounds, strict caps/types/profile/overlap/no-clobber,
forged or changed artifacts, workspace reservation/extent/lifetime/unwind and
owned-only cleanup. Preserve existing Python/Torch and Rust lanes, source identity
and no-model-download/global-install discipline. Training, recovery/publication
controller integration, within-owner/GPU state and empirical gates remain work.
Rollback removes the additive interface without changing resident semantics,
artifacts, receipts or release gates.
