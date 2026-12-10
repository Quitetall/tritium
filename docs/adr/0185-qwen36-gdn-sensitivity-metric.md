# ADR 0185 — Reproducible Qwen36 recurrence-sensitivity measurements

> **Renumbered 2026-12-09.** Formerly `0049-qwen36-gdn-sensitivity-metric.md`.
> ADR 0049 stays with the record committed first under that number,
> [`0049-output-candidate-replay-lineage.md`](./0049-output-candidate-replay-lineage.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Status: **PROPOSED** (2026-10-05)

- **Decider:** Brian Lam
- **Relates:** [ADR 0028](./0028-salt-v2-additive-ternarization.md),
  [ADR 0035](./0035-frontier-methods-integration.md), and
  [plan 0043](../plans/0043-salt-v2-sota-campaign.md) amendment A1.2.
- **Claim boundary:** This proposal defines how a future GDN-sensitivity
  measurement is computed. It records no model run, quality result, or gate pass.

## Context

Plan 0043 amendment A1.2 freezes eight matched-bpw, one-matrix PTQ probes and a
2x routing threshold: a DeltaNet probe routes its tensor class to refined-track
expectations when its terminal output divergence exceeds twice the median
full-attention output divergence. The receipt verifier checks finite curves,
common sequence-depth positions, and the routing rule, but currently does not
identify the divergence metric, sampled positions, or the recurrent state to
compare for a full-attention intervention. Two producers could therefore emit
different measurements that both satisfy the verifier.

This gap must be closed before the first probe. The protocol is sensitivity
screening only; it is not model-quality evidence and does not alter the 506-matrix
coverage requirement, Stage-8 gates, or PTQ/refined separation.

## Proposal

### Evaluation pairing

- Load one content-verified dense Qwen3.6 language reference and one frozen
  calibration partition containing exactly 512 sequences of 2,048 tokens.
- For each selected matrix, run the reference and a paired candidate on the same
  sequence, each with a fresh cache. The candidate differs only at the selected
  matrix, which is replaced by its matched-bpw SALT V2 PTQ projection. Every
  other tensor remains source precision.
- Sample one-based token positions **128, 512, and 2,048**. Runtime callbacks
  receive zero-based row positions, so the corresponding indexes are 127, 511,
  and 2,047. Every sequence and every probe uses these same positions.
- Preserve the exact pinned source identity, selected tensor name and ordinal,
  source-weight digest, ternary-artifact digest, recipe identity, calibration
  receipt, runtime identity, and machine identity in the measurement lineage.

### Output-divergence metric

At each sampled position, compare the final-normalized hidden vector for the
reference and candidate. For position `p`, define:

```text
D_out(p) = sqrt(sum_{s=1..512, h=1..H}
                     (candidate[s,p,h] - reference[s,p,h])^2
                 / (512 * H))
```

Accumulate squared differences in binary64 and take one square root after all
512 sequences. Do not normalize by the reference norm: a near-zero reference
must not create an unbounded ratio. Reject non-finite input or accumulation.
This is an absolute RMS hidden-state error, not KL divergence, logit error, or
task accuracy; reports must use that exact label.

### Recurrent-state-divergence metric

At each sampled position, compare the flattened fp32 recurrent matrix state
`[value_heads, key_head_dim, value_head_dim]` from the dense reference and
candidate at one deterministic observation layer:

- For a DeltaNet probe, use the probed DeltaNet layer.
- For a full-attention probe, use the immediately following DeltaNet layer.
  The selected full-attention probe must not be the final decoder layer; the
  preflight rejects a selection without a following DeltaNet layer.

For the selected layer's state size `S`, define:

```text
D_state(p) = sqrt(sum_{s=1..512, i=1..S}
                       (candidate_state[s,p,i] - reference_state[s,p,i])^2
                   / (512 * S))
```

Use binary64 accumulation and reject non-finite input or accumulation. This is
a diagnostic curve; it does not change tensor-class routing.

### Binding routing rule

For each probe, use `D_out(2,048)` as its terminal value. Let `C` be the median
of the four full-attention terminal values and `G` the maximum of the four
DeltaNet terminal values. Route each DeltaNet tensor class whose terminal value
is greater than `2 * C`; if `C` is zero, route every class with a positive
terminal value. State divergence and weight MSE remain diagnostic only. A
non-finite value, incomplete sequence, missing sample, or mismatched pairing
fails the measurement; it is never coerced to zero.

## Receipt and migration

The current sensitivity receipt schema does not identify these metric semantics
and is insufficient for campaign admission. Before measurement, introduce a
versioned receipt contract that names this metric definition (for example,
`qwen36-gdn-rms-hidden-v1`), freezes the three positions and state-layer rule,
and binds the exact verifier implementation digest. Keep the old receipt reader
for diagnostics, but do not admit its output as a measured campaign result.
The independent verifier must recompute the terminal routing decision from the
serialized curves and reject a mismatched metric identifier or position set.

Until this ADR is accepted and the versioned verifier is implemented and tested,
the existing A1.2 measurement gate remains **not executable for qualification**.
No model replay, probe, fitting, or spend is authorized by this proposal.

## Alternatives

1. **Leave “divergence” implementation-defined.** Rejected because different
   producers could satisfy the same structural verifier with incomparable
   numbers.
2. **Use per-layer weight MSE as the binding metric.** Rejected by A1.2 because
   it does not measure accumulated recurrent/output error.
3. **Use normalized RMS.** Not selected because near-zero reference vectors
   make the denominator unstable and can magnify irrelevant numerical noise.
4. **Use full-vocabulary KL at every position.** Not selected for this gate:
   the frozen observer naturally exposes final hidden states and recurrent
   state, while KL would add a distinct logits-comparison contract and cost.

## Acceptance gates

- Owner acceptance of this ADR before the first measurement.
- A v2 receipt schema and independent verifier with metric ID, exact positions,
  selected recurrent layer, source/artifact identities, and verifier digest.
- Synthetic hand-calculated tests for zero difference, nonzero RMS, mismatched
  dimensions, missing positions, non-finite values, zero control median, and
  routing exactly at versus just above the 2x boundary.
- A tiny deterministic model test proving paired reference/candidate collection
  is order-stable, uses fresh caches, restores the dense projection, and produces
  the same receipt body for repeated runs.
- A separate explicit campaign authorization before any pinned-Qwen probe runs.

## Rollback

If the owner rejects this proposal, preserve the draft and any synthetic tests,
but do not change A1.2's threshold or silently choose another metric. Return to
the owner for a replacement metric contract. If an accepted implementation is
later found incorrect, mark its receipts invalid, retain them for audit, and
require a new versioned contract and fresh measurement; never reinterpret old
curves under a new metric.
