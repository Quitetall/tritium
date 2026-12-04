# Native single-level refinement contract and lifecycle

Status: **PROPOSED implementation candidate**, 2026-10-22. Implements the
owner-confirmed single-explicit-level scope of ADR0109. It does not approve
numerical profiles, empirical claims or release activation.

Give native recovery a Rust-owned request and a separate registered lifecycle.
Bind the actual parent PackageId, explicit level, ModelId, recorded original
source and original evidence reference. Require explicit selected canonical
owners, child level name, declared objective/optional teacher source, typed
scale-only or alternating common-PV recipe, ordered weighted training and
validation content identities, and logical state/workspace/checkpoint/package
limits. Each training entry describes one update; intentional repetitions are
ordered entries, not an implicit shuffle/epoch policy. Train/validation declared
content identities must be disjoint; this is not semantic dataset decontamination.

Native recipe parameters are schema-owned data, not a second optimizer/fitter.
The native request ID has its own domain and must never reinterpret legacy PV
recipe/checkpoint identities. Algorithm admission and exact common recovery
state/update remain separate work. Recording a valid request does not implement
or qualify its selected numerical combination.

Use start, sparse durable-checkpoint and completion observations. Do not force a
whole-state hash or physical checkpoint for every optimizer update: checkpoint
observations advance a strict completed-update cursor over the declared ordered
schedule. Bind each checkpoint's raw bytes/length, native state identity and
complete selected-owner names/content IDs. Storage/layout/count vectors are
inherited from the parent, not duplicated in every event. Completion requires the final cursor,
exact last checkpoint, complete child tensor inventory and ordered finite parent/
child validation observations. It contains no quality-pass or release verdict.
Numerical replay and actual checkpoint-byte verification remain required before
production publication; hash-consistent metadata is not proof that recovery ran.

Request ID is BLAKE3 over `tritium.native-refinement.plan.v1\0` followed by JCS
of the schema's serde JSON value (the same value retained in its start event).
State binding is BLAKE3 over `tritium.native-refinement.state.v1\0`, request ID,
completed-update u64 little-endian and raw checkpoint BlobId. It scopes exact
checkpoint content; it is not an independently verified optimizer-state digest.

Add a distinct Refined ancestry interpretation under typed model schema1.1.
Keep schema1.0 bytes/meaning unchanged and reject Refined under1.0. Schema1.1 is
one complete refined level, not a multilevel set or a legacy-id relabeling. Bind
parent, request ID and actual recovery run/span/root; never label it Direct PTQ.
Preserve all unselected tensor bytes/storage and all assets, and retain selected
layout/law/basis/allocation while changing only declared trained content. A child
whose deployed values did not change may keep its semantic ModelId; its distinct
package/provenance must not invent a different model-content identity or prove
quality improvement. Existing old readers reject the unknown profile/tag.

Parent admission must bind actual typed package metadata/IDs to already verified
conversion, import or refined ancestry. Verify the parent's original log, not a
JSON object resealed as if it were original evidence. Fold against the caller's
frozen requested plan, with mismatched parent/level/source/recipe/data/cursors,
incomplete observations and PTQ relabeling rejected. The structural view is not a
publication or qualification capability: native refine remains unavailable until
the common numerical producer, exact state replay and no-clobber child publisher
are integrated. No existing completed-conversion gate is broadened.

Alternatives rejected: reuse of PTQ completion/Direct ancestry loses recovery
lineage; a schema1.0 tag addition hides compatibility change; per-step checkpoint
requirements impose unnecessary model-scale I/O; an opaque optimizer hash alone
does not specify a replayable Rust-owned recipe. Generate schema projections from
the owning Rust types and preserve prior readers/checkpoints. Rollback removes
the additive profile/registrations and rejects new records, never rewrites history.
