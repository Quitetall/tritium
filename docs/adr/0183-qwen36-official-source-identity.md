# ADR 0183 — Separate official Qwen3.6 source identity from measured admission

> **Renumbered 2026-12-09.** Formerly `0046-qwen36-official-source-identity.md`.
> ADR 0046 stays with the record committed first under that number,
> [`0046-salt-v2-g256-scale-geometry.md`](./0046-salt-v2-g256-scale-geometry.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Status: **PROPOSED** (2026-09-30)

- **Decider:** Brian Lam
- **Relates:** ADR 0033 (v1.1 release gates), ADR 0028 (SALT V2), plan 0043 (Qwen3.6 flagship)
- **Implementation:** plan 0057

## Context

The Qwen3.6 source-admission receipt proves a measured tensor inventory and
content-bound proof. It intentionally reports
`official_payload_authenticated=false`; the release verifier rejects a receipt
that claims otherwise. Separately, the pinned Hub snapshot can be checked
against the immutable official file inventory and joined to the semantic model
identity measured by preflight.

The two facts must remain separate. A mutable manifest field or a caller's
revision string cannot authenticate bytes, while checksum verification alone
does not prove that the content is the measured semantic model. The v1.1
release and Qwen campaign need both proofs bound together before the official
flagship campaign is authorized.

## Decision proposed

1. Preserve `tritium.qwen36-source-admission.v1` unchanged and unauthenticated.
   It remains evidence of measured source inventory only.
2. Add a distinct, versioned official-source-identity receipt. It records the
   exact repository/revision, canonical Hub file-manifest digest, per-file
   verification results, measured source `ModelId`, semantic manifest ID,
   source proof ID, and the parent source-admission receipt ID.
3. Issue that receipt only after a separate verifier checks the local snapshot
   against the pinned official Hub metadata and confirms the frozen semantic
   identity tuple. The source-admission receipt is a required input, never
   rewritten or upgraded.
4. Require the source-admission and official-source-identity receipts to be
   present, parent-linked, and identity-equal for the `qwen-source-admission`
   release gate. Require the same typed registration before starting the
   flagship tensor-master campaign. Existing measured receipts remain valid
   inventory evidence but cannot authorize that campaign.
5. Keep quality, task-retention, runtime, physical-byte, rate, and SOTA gates
   unchanged. Passing source identity says nothing about conversion completion,
   model quality, deployment, or release readiness.

## Compatibility and migration

The v1 source-admission schema and its status tags do not change. The new
receipt is additive and content-addressed. Previously generated source
admission receipts remain `measured-awaiting-official-registration`; they are
not retroactively promoted. Release registries that contain only source
admission continue to fail the combined gate until the separate receipt is
registered. Unknown, mismatched, stale, or unparented identity receipts fail
closed.

## Rollback

If the verifier or binding is found incorrect, do not start or continue a
campaign from the affected registration. Preserve both receipts and the failed
verification evidence, correct the verifier in a new schema/version, and
re-run it over the pinned source. Do not remove the identity requirement or
rewrite prior receipts to recover a green gate.

## Acceptance boundary

This is a proposal for owner decision. Until accepted, the current script and
local receipt are exploratory evidence only; they do not alter campaign
authorization or the release-gate contract.
