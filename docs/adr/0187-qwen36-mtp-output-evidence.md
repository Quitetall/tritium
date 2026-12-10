# ADR 0187 — Give Qwen3.6 MTP refinement its own output-evidence contract

> **Renumbered 2026-12-09.** Formerly `0051-qwen36-mtp-output-evidence.md`.
> ADR 0051 stays with the record committed first under that number,
> [`0051-cooperative-inference-cancellation.md`](./0051-cooperative-inference-cancellation.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Status: **PROPOSED** (2026-10-08)

- **Decider:** Brian Lam
- **Relates:** [ADR 0033](./0033-v11-full-public-release.md),
  [ADR 0035](./0035-frontier-methods-integration.md),
  [ADR 0186](./0186-qwen36-refined-child-replay.md),
  [plan 0043](../plans/0043-salt-v2-sota-campaign.md), and
  [plan 0054](../plans/0054-frontier-methods-integration.md) workstream B3.
- **Claim boundary:** This proposal authorizes no Qwen fitting, MTP refinement,
  model-quality claim, or release-gate pass.

## Context

The fixed-trit B3 refit path now has a bounded activation-window builder and an
immutable-child replay path for language projections. The current
`OutputReconstructionScope`, `TSQ36SB v1`, and `TSQ36EX v1` evidence describe
language transformer blocks and final language logits. Their activation caches
are addressed by language-layer indices. They cannot name MTP tensor roles,
MTP input activations, draft positions, or drafter logits.

Treating an MTP output as a language block or final LM logit would make a valid
looking receipt describe a different computation. Extending the frozen v1
encoding in place would also make existing readers unable to distinguish old
language-only evidence from evidence that claims a new scope.

## Proposal

Add a separate, versioned MTP output-evidence family for Qwen3.6. Keep
`TSQ36EX v1`, `TSQ36SB v1`, and the language-only `TSV2OUT v2` meanings and
canonical bytes unchanged. The MTP evidence must be referenced by immutable
child lineage and must be freshly produced by reopening and executing that
child; it must never be synthesized from the parent's language logits.

Before implementation, plan 0054 must freeze a canonical MTP scope descriptor
that identifies, at minimum:

- the MTP module/tensor role and drafter depth;
- the exact source token positions and draft horizon represented by each batch;
- the teacher MTP input activations and target outputs, with source/checkpoint,
  tokenizer, sequence, and held-out split identities;
- the student MTP input activations and runtime-produced draft logits used for
  candidate scoring;
- objective, temperature, counts, numeric evidence domain, and deterministic
  ordering; and
- the selected immutable child identity, its admitted parent identity, and the
  exact MTP scale-update set.

Use a distinct versioned MTP scope/replay receipt (proposed family `TSQ36MR`)
and bind it from a new version of the refined-candidate receipt. The final
wire-format name and field encoding are frozen only after the plan supplies
canonical fixtures. Language scopes remain in `TSQ36SB`; MTP evidence is
additive and explicitly typed. A missing MTP receipt means MTP quality is
unknown, not inherited from language-only evidence.

The MTP verifier must reopen the exact teacher and child artifacts, validate
tensor-role coverage and parent/child lineage, replay the exact token batches,
derive outputs itself, and reproduce the receipt. Caller-provided logits,
claimed labels, or language-only receipts cannot satisfy MTP coverage. MTP
draft-quality evidence remains distinct from speculative-decoding acceptance,
speedup, and end-to-end language-quality evidence; each requires its own frozen
metric and gate under plan 0043.

## Alternatives

1. **Encode MTP as language blocks or final logits.** Rejected: the semantics,
   tensor indexing, activation source, and output positions differ.
2. **Extend `TSV2OUT v2` or `TSQ36SB v1` in place.** Rejected: this changes
   frozen canonical bytes and makes old readers ambiguous.
3. **Keep MTP structurally loadable but omit output evidence.** Rejected for
   MTP-refinement claims: package loading alone cannot establish that the
   drafter's outputs improve or even match the teacher.

## Acceptance gates

- Owner acceptance before this proposal is treated as a stable public contract
  or used in a measured campaign.
- Plan 0054 freezes exact MTP scopes, activation provenance, objective, batch
  ordering, receipt version, and canonical fixtures before implementation.
- Strict encoder/parser and independent replay verifier reject unknown versions,
  noncanonical scope order, omitted tensor roles, invalid draft positions,
  teacher/source drift, altered outputs, stale child bytes, and swapped parent
  lineage.
- Deterministic CPU fixtures prove teacher/student MTP replay and immutable-child
  binding; existing language-only v1 golden bytes remain unchanged.
- CUDA identity/update and replay parity are required before CUDA claims.
- Real-checkpoint quality, acceptance-rate, speedup, physical-byte, and release
  claims remain governed by the unchanged plan-0043 gates and independent review.

No model-scale run, paid compute, artifact publication, or release promotion is
authorized by this proposal.
