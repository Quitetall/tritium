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

## Renumbered records

Two lines of work numbered ADRs independently before the records were consolidated on
2026-12-03, and three implementation amendments to ADR 0033 were filed as separate records
under its number. On 2026-12-09 each duplicated number stayed with the record committed
first under it, in this repository or in `Quitetall/tritium-research`, and every later
record took the next unused number. That keeps every citation already in either repository's
history, including commit messages, pointing at the record it meant. References in this
repository were updated; each renumbered file names its former filename.

| Old | Kept by (first commit; record date) | Renumbered (first commit; record date) | New |
|---|---|---|---|
| 0020 | `0020-v1x-salt-distillation-capstone.md` (2026-07-07 09:02, `5b0cf5d2`; 2026-07-07) | `0020-kv-cache-precision-ladder.md` (2026-07-07 15:16, `e7198746`; 2026-07-09) | [0179](./0179-kv-cache-precision-ladder.md) |
| 0033 | `0033-v11-full-public-release.md` (2026-07-20, `20431c57`; accepted 2026-07-30) | `0033-native-cache-observations-2026-10-09.md` (2026-10-09, research `258a1bb`; 2026-10-09) | [0180](./0180-native-cache-observations-2026-10-09.md) |
| 0033 | | `0033-qwen-weight-state-isolation-2026-10-09.md` (2026-10-09, research `5bf90a9`; 2026-10-09) | [0181](./0181-qwen-weight-state-isolation-2026-10-09.md) |
| 0033 | | `0033-qwen-loaded-package-execution-binding-2026-10-09.md` (2026-10-09, research `7a9ea94`; 2026-10-09) | [0182](./0182-qwen-loaded-package-execution-binding-2026-10-09.md) |
| 0046 | `0046-salt-v2-g256-scale-geometry.md` (2026-10-03, `536236e0`; 2026-10-03) | `0046-qwen36-official-source-identity.md` (2026-12-04, `6c78ec1c`; 2026-09-30) | [0183](./0183-qwen36-official-source-identity.md) |
| 0048 | `0048-serving-artifact-package-identities.md` (2026-10-04, research `4fbd94f`; 2026-10-04) | `0048-onnx-cross-runtime-numerical-equivalence.md` (2026-12-04, `6c78ec1c`; 2026-10-05) | [0184](./0184-onnx-cross-runtime-numerical-equivalence.md) |
| 0049 | `0049-output-candidate-replay-lineage.md` (2026-10-05, research `24d33fb`; 2026-10-05) | `0049-qwen36-gdn-sensitivity-metric.md` (2026-12-04, `6c78ec1c`; 2026-10-05) | [0185](./0185-qwen36-gdn-sensitivity-metric.md) |
| 0050 | `0050-body-lifetime-request-admission.md` (2026-10-09, research `cf87814`; 2026-10-09) | `0050-qwen36-refined-child-replay.md` (2026-12-04, `6c78ec1c`; 2026-10-08) | [0186](./0186-qwen36-refined-child-replay.md) |
| 0051 | `0051-cooperative-inference-cancellation.md` (2026-10-09, research `ddf1b75`; 2026-10-10) | `0051-qwen36-mtp-output-evidence.md` (2026-12-04, `6c78ec1c`; 2026-10-08) | [0187](./0187-qwen36-mtp-output-evidence.md) |
| 0052 | `0052-cuda-owner-stream-isolation.md` (2026-10-10, research `a5aee80`; 2026-10-10) | `0052-salt-v2-master-scale-geometry.md` (2026-12-04, `6c78ec1c`; 2026-10-09) | [0188](./0188-salt-v2-master-scale-geometry.md) |
| 0108 | `0108-bounded-native-artifact-access.md` (2026-10-21, research `010abad`; 2026-10-21) | `0108-tritium-lab.md` (2026-12-04, `6c78ec1c`; 2026-10-16) | [0189](./0189-tritium-lab.md) |

`6c78ec1c` is the 2026-12-04 consolidation commit; a record first committed there had never
been committed before. Short hashes marked "research" are in `Quitetall/tritium-research`;
the others are in this repository.

**Where the two possible rules disagree.** For five numbers the record with the earlier
stated date was committed later: 0046, 0050, 0051, 0052 and 0108. Ranking by stated date
would instead keep 0046 for the source-identity record, 0050 for refined-child replay, 0051
for MTP output evidence, 0052 for SALT V2 master geometry and 0108 for `tritium-lab`, and
move G256 geometry, body-lifetime admission, cooperative cancellation, CUDA owner streams and
bounded native artifact access. Commit order was chosen because:

- the records it keeps are the ones already cited by number from code (`tritium-serve`,
  `tritium-cuda`, `tritium-nn`), plan 0052, the threat model, 13 research notes and the
  research repository. Two of them are implemented and one is being implemented; of the five
  it moves, four are proposed and one (refined-child replay) is accepted;
- a stated date is self-reported, and the records that lose were never committed before the
  consolidation;
- eight branches created before the consolidation add
  `0046-salt-v2-g256-scale-geometry.md` at that path. Under commit order the file stays
  there, so merging them cannot bring back a second ADR 0046.

The other six numbers come out the same under either rule. No local or `origin` branch adds a
renumbered record at its old path (checked 2026-12-09).

The ADR 0033 amendments are titled "(implementation amendment to ADR 0033)". ADR 0033 itself
also has a shorter section with ADR 0180's decision; ADR 0180 is the fuller record.
