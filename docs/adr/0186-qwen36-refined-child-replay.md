# ADR 0186 — Bind refined Qwen candidates to immutable child packages

> **Renumbered 2026-12-09.** Formerly `0050-qwen36-refined-child-replay.md`.
> ADR 0050 stays with the record committed first under that number,
> [`0050-body-lifetime-request-admission.md`](./0050-body-lifetime-request-admission.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Status: **ACCEPTED** (2026-10-08)

- **Decider:** Brian Lam
- **User decision (2026-10-08):** refined candidates are immutable child
  packages with their own identity and replay, not updates reapplied to an
  admitted parent under a versioned scope receipt.
- **Relates:** [ADR 0028](./0028-salt-v2-additive-ternarization.md),
  [ADR 0035](./0035-frontier-methods-integration.md),
  [plan 0043](../plans/0043-salt-v2-sota-campaign.md), and
  [plan 0054](../plans/0054-frontier-methods-integration.md) workstream B3.
- **Claim boundary:** This proposal defines candidate identity and execution
  evidence for fixed-trit scale refinement. It records no model-quality result,
  model run, or release-gate pass.

## Context

The output-reconstruction path can produce fixed-trit scale updates, and the
format layer now has a writer for materializing those updates into a distinct,
strictly reopened SALT V2 child package. That child binds the parent package ID,
canonical update-set digest, child package ID, and their lineage identity.

The current Qwen execution receipt (`TSQ36EX v1`) and output-scope receipt
(`TSQ36SB v1`) describe the admitted profile package. Their execution session
loads and replays that package. The v1 candidate ID is derived from that same
campaign execution. A fixed-trit scale-update candidate instead has an identity
derived from its exact update set. Replaying the parent while labeling the
result with the child candidate would therefore assert evidence for a model that
was not executed.

The current API correctly rejects that mismatch. Reusing either existing v1
receipt for a child would weaken the evidence boundary. A new receipt and a
fresh child execution path are required before sliding-window output evidence
can be admitted for a refined candidate.

## Proposal

Use an immutable child package as the candidate artifact. Add a distinct,
versioned `TSQ36RC v1` refined-candidate binding; do not change the meaning or
canonical bytes of `TSQ36EX v1` or `TSQ36SB v1`.

The child execution capability must be derived from an already admitted parent
profile and must bind all of the following:

- parent `TSQ36EX v1` receipt identity and its campaign, admission, selection,
  source, master-set, profile, parent-package, and preserved-package lineage;
- the strictly reopened child package identity, its parent-package identity,
  canonical scale-update-set digest, and child-lineage identity;
- the output-reconstruction specification and selected output receipt,
  including the exact child candidate identity;
- the exact token stream and batch geometry, runtime/backend identity, and
  fresh child replay output-scope evidence.

The producer must reopen and validate the child before model construction. It
must verify that the child preserves the parent's tensor names, shapes,
transforms, plane counts, packed trits, and all scales outside the declared
update set. The candidate model must be constructed from that child and the
parent's admitted preserved tensors and source assets. The capability must then
execute the exact admitted token batches through that child model and derive the
scope evidence from runtime outputs. It must not accept caller-supplied output
digests, labels, or a replay of the base model as child evidence.

`TSQ36EX v1` remains the separately identifiable parent execution receipt.
`TSQ36SB v1` remains a binding for the parent candidate only. A `TSQ36RC v1`
receipt may reference both, but it must make the refined child the explicit
subject of its own execution and scope evidence. Replaying a refined receipt
must freshly reopen the parent admission and child package, reconstruct the
candidate model, and reproduce the receipt exactly.

The child package is a research/refinement artifact, not a newly selected
release profile. It does not rewrite the parent's allocation receipt, physical
byte limits, quality result, or release status. A child can be promoted only
through the existing independent allocation, physical accounting, quality,
and release gates.

## Alternatives

1. **Keep binding output scopes to the base package.** Rejected: it cannot prove
   that a scale-refined candidate produced the committed outputs.
2. **Mutate the admitted model in place and retain the v1 receipt.** Rejected:
   the receipt's package identity would name the parent while runtime weights
   represent the child, and replay could not reconstruct the candidate from the
   receipt lineage.
3. **Add updates to the existing `TSQ36SB v1` encoding.** Rejected: this changes
   a frozen wire contract and risks readers interpreting updated-candidate
   evidence as parent evidence. A distinct magic/version keeps the boundary
   explicit.

## Acceptance gates

- Strict parser/encoder and independent verifier for `TSQ36RC v1`, including
  canonical-byte, checksum, bounds, and unknown-version rejection.
- Fixture tests proving child package identity and exact update-set lineage are
  bound; undeclared scale changes, trit changes, tensor-coverage changes,
  swapped parents, stale child bytes, and wrong candidate IDs are rejected.
- Deterministic runtime tests showing that fresh replay of the child reproduces
  its receipt, while replaying the parent or a different child fails.
- Existing `TSQ36EX v1` and `TSQ36SB v1` golden bytes remain unchanged and
  continue to reject child evidence as parent evidence.
- CPU end-to-end child admission and replay pass before any model-scale
  refinement. CUDA parity and physical-allocation receipts are required before
  CUDA performance or resident-byte claims.
- Independent quality evaluation remains separate. A passing binding proves
  candidate lineage and execution only; it does not prove improvement.

No model replay, Qwen fitting, refinement, paid compute, or release promotion is
authorized by this proposal.
