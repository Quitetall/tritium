# Papers I and II · Qwen4 allocation with matched random upgrades

## Suggested lead

The plan closest to BF16 by average full-vocabulary KL produced the fewest
correct answers among the five extra-plane plans. The experiment cannot
pick a superior allocation. Use a connected pair of plots for accuracy
and divergence. Include the random control in both.

## Paper I · Answer changes

All 40 layers ran on CPU for the second archived zero-shot question in
each of 57 MMLU subjects. These IDs are disjoint from the earlier
[12-question pilot](qwen-matched.md). They are drawn from an existing
development benchmark. A single question per subject cannot establish
subject performance. Count this as 57 paired observations, not 513
independent samples.

| Condition | Correct | Changed choices vs BF16 | Mean KL from BF16 (nats) |
|---|---:|---:|---:|
| BF16 | 51 | 0 | 0 |
| Simulated INT8 | 51 | 0 | 0.08997 |
| Simulated INT4 | 47 | 4 | 0.40281 |
| P2 | 48 | 9 | 0.84905 |
| P2 plus weight-error upgrades | 49 | 8 | 0.77956 |
| P2 plus random upgrades | 47 | 8 | 0.73207 |
| P2 plus routing upgrades | 49 | 8 | 0.89154 |
| P2 plus activation upgrades | 49 | 8 | 0.82787 |
| P2 plus routing-weighted gains | 48 | 9 | 0.80982 |

INT8 preserved all 57 letter choices despite nonzero distribution changes.
Uniform P2 gained three correct answers and lost six against BF16. Use
the same definition of disagreement throughout. Distinguish the answer
letter from free-generation behavior. These integer controls round the same
BF16 projections in groups of 64 and execute in BF16. No time or memory
comparison to packed integer engines follows.

## Paper II · Upgrade policies

Calibrate on the previous 12 prompts without answer labels. Capture real
non-padding hidden rows and top-eight routes from the P2 stream. For each
expert compare the BF16 expert output with the existing P2 and P3 fits at
those inputs. Activation gain is the reduction in summed squared output
error. Routing ranks by summed squared routing mass. Weighted gain multiplies
each row's gain by its squared routing coefficient before summation. These
scores omit cross-expert terms and downstream interactions. The evaluation
streams recompute their own routes. Report the fixed layer allocation as
a limitation because it was selected by the weight objective.

For every rule select two experts at layer 11 and 62 at layer 23. Replace
both routed projections with the corresponding joint three-plane fit.
The 53,479,424-byte additional tensor budget includes slot maps. Draw
one random control without replacement with seed 20261228 plus the layer
index. Only the weight-error plan has a physical adaptive checkpoint. For
the other policies the harness swaps the selected fits in memory and
restores the P2 tensors between runs. It checks that the weight plan
reproduces the actual adaptive checkpoint's hidden state exactly at
both modified layers. All streams share the original BF16 PLE rows.

| Rule | Changed vs P2 | Gains / losses | Lower KL on | Median paired KL delta | Mean delta excluding biggest improvement |
|---|---:|---:|---:|---:|---:|
| Weight | 4 | 2 / 1 | 32 | −0.00036 | −0.04179 |
| Random | 8 | 3 / 4 | 29 | −0.00009 | −0.07985 |
| Routing | 6 | 3 / 2 | 27 | +0.00041 | +0.08426 |
| Activation | 6 | 3 / 2 | 28 | +0.00018 | +0.02530 |
| Weighted | 6 | 2 / 2 | 25 | +0.00220 | +0.00488 |

Keep every question in the primary comparison. The last column checks
sensitivity to one observation. For activation and weighted gain, the
mean advantage disappears in that check. Next use several random draws,
more calibration prompts, a fresh evaluation set and sequential refitting.
Do not promote a default based on a one-answer difference.

## Paper IV · Serving gate

The 64-expert checkpoint passed the host inventory and source checks.
Four small CUDA resident tests passed on the RTX 4090, covering greedy
agreement with a host reference and batched versus token-by-token prefill
with and without Q8 mixers. Two broader fixture runs were interrupted by
the pressure monitor. The idle-device QSA test was excluded. The full
adaptive model cancellation and replay test compiled but was not run.
The public two-plane allowlist and uniform prepack restrictions remain.
Full-model device parity, memory headroom, cancellation, both stop IDs,
interface parity, independent verification and explicit profile admission
are still required. Production serving remains unqualified.

## Reproduction

Study code `d38e11d65e10e079c885146c486b9428eeffddba` and the later
[mask controls](pretrained-plasticity.md). Use the same PTQ environment
and pinned inputs as the first pilot, plus the mixed P3 layers 11 and 23.
An optional restart path is for a single trusted, immutable run. Never
reuse it with different weights, inputs or code. Preserve earlier JSONL
layer records if resuming. Analysis requires every layer once in order.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python scripts/qwen_matched.py \
  "$BF16" "$P2" "$ADAPTIVE" "$DATA" "$INPUTS" "$RECEIPT" \
  --third "$P3" > "$RUN/quality.jsonl"
python scripts/plasticity_results.py quality "$RUN/quality.jsonl"
```
