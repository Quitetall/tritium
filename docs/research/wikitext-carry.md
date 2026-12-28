# Papers III and V · WikiText-2 transformer follow-up

## What to put in the paper

Lead with the paired state and loss comparison. A base plane that stays
fixed early in training can start moving later. Across the five follow-up
seeds the first move occurred between steps 482 and 1,418. Plot those
events before presenting the frozen-base ablation. Describe the frozen
base as a fixed **random ternary projection** with a trainable additive
correction. It is not a pretrained model.

## Methods and limits

CPU research runs on an i9-14900K with PyTorch 2.11.0. Implementation at
`9189759d1c6548c3f329e7935d8fd73ecdf3dda4`. The three-layer causal decoder
has width 96, four heads, context 64, pre-normalization and a GELU MLP of
width 192. There are 221,184 ternary-eligible projection positions and
56,896 other parameters (278,080 total positions, versus 26,048 in the
[previous pilot](paper-findings.md)). P2 adds a trit per projection
position. All arms use float gradients and AdamW on the remaining
parameters. This is a research port of the update rules. It does not
measure native training throughput or integer-only training.

Use WikiText-2 raw v1 revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
Join the Arrow text rows with newlines, keeping empty rows, then encode
as UTF-8. The train pool is 10,951,562 bytes. Sample eight windows of 64
targets with replacement per update. At 2,000 steps that is 1,024,000
training targets per run, not a complete epoch. Evaluate the same 1,024
evenly spaced nonoverlapping 65-byte windows from the 1,148,007-byte
validation split, using the first byte in each window as context. Report
mean negative log likelihood in bits per predicted byte, lower is better.
The official test split was untouched. This is new text for this training
series. It is unrelated to the previous manual-based evaluation scale.

Projection rate 16, except the faster one-plane controls at 80. The
second plane contributes half a trit and uses rate 256 before applying
the half-scale gradient. The continuous full control clips to ±1.5 at
rate 80. These rates give the same nominal combined continuous step
before clipping and rounding. Actual update dynamics differ. Use signed
8-bit stochastic residuals or the 32-bit Q16 carry. Precision, rounding
and saturation range vary together. Do not assign causal effects to bit
width alone. Frozen STE uses a floating master for the correction only.

## Paper III · precision and rate

Discovery means over seeds 11, 12 and 13. The 2,000-update runs restart
from the same seed. The 500-update runs are not independent replications
of the first quarter of those trajectories.

| Projection rule | 500 steps | 2,000 steps |
|---|---:|---:|
| Continuous SGD, rate 80 | 3.52359 | 2.97137 |
| One plane STE, rate 16 | 3.57878 | 3.47448 |
| One plane carry 8, rate 16 | 3.57875 | 3.47100 |
| One plane STE, rate 80 | — | 3.25389 |
| One plane carry 8, rate 80 | — | 3.24153 |
| One plane Q16, rate 80 | — | 3.23888 |
| Two Q16 planes | 3.54433 | 3.10110 |
| Frozen base, Q16 | 3.54433 | 3.10181 |
| Frozen base, carry 8 | 3.54542 | 3.10220 |
| Frozen base, STE | — | 3.10051 |
| Frozen base, continuous correction | — | 3.02337 |

The gain from increasing the single-plane step is larger than the
difference between STE and carry at either rate. Preserve the continuous
controls. The continuous correction allows interpolation between trits.
Its changed float coordinates are not discrete transitions.

## Paper V · activation of the base plane

In all three discovery seeds, two-plane Q16 made zero base moves by
step 500. Freezing reproduced the two recorded loss checkpoints exactly.
In the longer runs, base moves began at 1,383, 1,329 and 985 respectively.
The apparent equivalence is horizon dependent. Adding a plane halfway
through the 500-step pilot yielded 3.57902 versus 3.54433 when both
were present from the start. This was a single schedule.

## Follow-up on seeds 14–18

The primary paired comparison and settings were recorded before the
five new seeds. All conditions use the same validation text. This tests
seed variability only. Do not claim equivalence or superiority.

| 2,000 updates | Mean bits/byte | Sample SD | Projection state bytes |
|---|---:|---:|---:|
| Continuous SGD, rate 80 | 2.97463 | 0.02653 | 0 |
| Two Q16 planes | 3.08141 | 0.02017 | 1,769,472 |
| Frozen base, STE | 3.09000 | 0.02168 | 884,736 |
| Frozen base, Q16 | 3.08964 | 0.02399 | 884,736 |
| Frozen base, carry 8 | 3.08304 | 0.01672 | 221,184 |

Carry 8 minus matched frozen STE by seed was −0.01983, +0.00274,
+0.00144, −0.01656 and −0.00259. Mean −0.00696, sample SD 0.01051.
Discovery had the opposite mean sign (+0.00170). The follow-up
difference against fully trainable P2 was +0.00164. Add 455,240 shared
AdamW bytes to every state count. Frozen carry 8 saves 75% of projection
state versus frozen STE and 87.5% versus two Q16 planes. Those become
49.5% and 69.6% including shared optimizer state. Each trit plane also
requires 221,184 model bytes. Exclude gradients, temporaries, activations,
instrumentation and allocator overhead from these savings.

## Reproduce

Use the cached Arrow directory as WIKI and a new output directory as RUN.
For the first study omit the flag. For the second use --freeze-base.
The table command checks the exact inventory and split structure.

```bash
export CUDA_VISIBLE_DEVICES=""
for study in training freeze long fast residual confirm; do
  args=(--steps 2000 --seeds 11 12 13)
  case "$study" in
    training) args=(--steps 500) ;;
    freeze) args=(--steps 500 --freeze-base) ;;
    long) args+=(--long) ;;
    fast) args+=(--fast-controls) ;;
    residual) args+=(--residual-controls) ;;
    confirm) args=(--confirm --steps 2000 --seeds 14 15 16 17 18) ;;
  esac
  python scripts/wikitext_carry.py "$WIKI" "${args[@]}" > "$RUN/$study.jsonl"
  python scripts/matched_results.py "$study" "$RUN/$study.jsonl"
done
```

The six panels contain 91 training executions. Three two-plane repeats
at 500 steps and three frozen 8-bit repeats at 2,000 steps are controls,
leaving 85 distinct seed, schedule and horizon combinations. The next
test should separate saturation and rounding, independently tune the
continuous and discrete controls, and reserve a new evaluation corpus.
