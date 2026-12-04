# ADR 0042: Provisional Qwen3.6 Language/MTP Serving via LAMU

- Status: Accepted for research use
- Date: 2026-09-15

## Context

The original campaign report said it had produced a sealed language/MTP artifact
with all 506 in-scope matrix tensors. **Correction (2026-10-03): that report is
not verified evidence of a completed fit.** The 2026-09-29 release-candidate
audit found no published additive-master receipts or completion seal in the
discovered campaign workspace; its two bundle variants were unauthenticated and
incomplete. The recorded workspace path is now unavailable, so its present
contents are unknown. Reconcile the durable workspace and source identity under
[plan 0057](../plans/0057-qwen36-official-source-identity.md) before any
campaign resume or completion claim.

Vision remains deferred and official payload registration remains pending.
Strict release admission must stay fail-closed, while researchers need
coherence testing. Tritium server already speaks LAMU's OpenAI wire protocol.
This ADR authorizes only loopback research serving; it does not establish that
the model weights are complete, authenticated, or release-qualified.

## Decision

Add explicit `--allow-incomplete-bundle` and
`TRITIUM_ALLOW_INCOMPLETE_BUNDLE=1` research mode. It applies only to bundles,
requires loopback, validates computed `trp1_` package IDs plus all structural
and ledger checks, labels startup provisional, emits warning, and records
`provisional: true` in startup receipt. It never changes `complete_model`,
official authentication, release SBOM gates, or non-loopback admission.

LAMU or any OpenAI client may target `http://127.0.0.1:8100/v1`.

## Consequences

Local researchers can inspect generated text. Provisional receipts prove only
local execution; they do not prove quality, performance, completeness, or
release qualification. Deferred vision and source registration remain blockers.

## Rollback

Remove flag, provisional constructor, and receipt field. Strict serving remains.
