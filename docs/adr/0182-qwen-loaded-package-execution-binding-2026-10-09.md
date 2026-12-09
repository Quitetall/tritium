# ADR 0182 — Qwen loaded-package execution binding (implementation amendment to ADR 0033)

> **Renumbered 2026-12-09.** Formerly `0033-qwen-loaded-package-execution-binding-2026-10-09.md`.
> ADR 0033 stays with the record committed first under that number,
> [`0033-v11-full-public-release.md`](./0033-v11-full-public-release.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Date: 2026-10-09
Status: implementation contract; empirical release gates remain unproven
Parent: ADR 0033; plan 0043; Qwen weight-state isolation amendment (ADR 0181)

## Problem

The loaded Qwen SALT model keeps a historical package receipt. Successful
in-place scale fitting changes the runner's weight-state identity, but the
untrusted block-output and final-logit transcript paths still name the loaded
package. A real loaded-bundle regression reproduced this twice: changed weights
returned an `Ok` transcript bearing the parent package identity. Untrusted
evidence must still describe the artifact actually executed.

## Decision

Retain the runner identity captured at successful package assembly. All methods
that emit package-bound execution transcripts compare the current runner with
that captured identity before consuming batches, executing, or calling any
observer. A mismatch returns `NnError::Provenance`; re-execution aliases use the
same guard. Rejected updates leave package execution available. Even a
numerically identical successful update invalidates the binding, as required
by the weight-state isolation amendment.

An immutable scale-update child loaded through the existing lineage path
captures its own assembled identity and may emit transcripts naming that child.
The load receipt remains historical and is not rewritten into a claim about
subsequent mutable weights. Fresh-cache ordinary inference and candidate-shaped
untrusted output-scope measurements remain available: the latter contain no
loaded-package identity and require separate campaign-owned admission. Caller
candidate labels never become artifact provenance.

No transcript schema, numerical tolerance, backend qualification, or empirical
release gate changes. This guard is not a production MTP oracle or quality gate.

## Migration and rollback

Persist and reload an immutable child before requesting package-bound evidence
for fitted weights. Existing parent/child inference interfaces remain intact.
Do not restore stale parent labeling on rollback; leave affected evidence
admission blocked until the exact loaded-state binding is enforced.

## Verification obligations

The real bundle fixture must prove parent and immutable-child transcripts,
rejected-update preservation, successful-update rejection for final logits,
blocks, state observers and re-execution aliases, and zero input/observer side
effects on rejection. Fresh-cache inference and untrusted candidate scopes must
still work. Host tests establish this logical boundary only; physical backend,
checkpoint-scale quality and independent release review remain separate gates.
