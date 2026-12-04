# Promoted decision records

This directory holds the ADRs whose decision **shipped**. It is not the full research
record — see [`docs/RESEARCH.md`](../RESEARCH.md) for the split and the reason for it.

Each entry names the change that implemented it. That citation is the promotion
criterion: an ADR without one does not belong here yet.

| ADR | decision | shipped in |
|---|---|---|
| _(none promoted yet)_ | | |

## Promoting a record

1. Confirm the decision is actually implemented in this repository — code merged, not
   merely planned or measured.
2. Copy the ADR from `Quitetall/tritium-research` into this directory, unchanged.
   Promote the campaign plan it was measured against alongside it, so the
   preregistered gate arrives with the decision.
3. Add a row above citing the implementing PR or commit.
4. If the record contains a claim later retracted, do not silently edit it — append a
   dated amendment. The point of publishing a frozen gate is that it stays frozen.

## Why this is manual

"Did this ship, and does a reader of the codebase benefit from it?" is a judgement.
It also cannot be derived from the records themselves today: of 41 ADRs, 18 carry no
status line and exactly one says `IMPLEMENTED`.

## Number collisions to resolve

Two lines of work numbered ADRs independently before the records were consolidated on
2026-12-03. Both files are kept under their original names; nothing was renumbered,
because other records and code comments cite these numbers. The owner decides which
side keeps each number.

| Number | From the research repository | From the code checkout |
|---|---|---|
| 0046 | `0046-qwen36-official-source-identity.md` | `0046-salt-v2-g256-scale-geometry.md` |
| 0048 | `0048-serving-artifact-package-identities.md` | `0048-onnx-cross-runtime-numerical-equivalence.md` |
| 0049 | `0049-output-candidate-replay-lineage.md` | `0049-qwen36-gdn-sensitivity-metric.md` |
| 0050 | `0050-body-lifetime-request-admission.md` | `0050-qwen36-refined-child-replay.md` |
| 0051 | `0051-cooperative-inference-cancellation.md` | `0051-qwen36-mtp-output-evidence.md` |
| 0052 | `0052-cuda-owner-stream-isolation.md` | `0052-salt-v2-master-scale-geometry.md` |
| 0108 | `0108-bounded-native-artifact-access.md` | `0108-tritium-lab.md` |
