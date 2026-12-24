# Separate layer rates for the direct two-counter rule

Separate update sizes for the hidden and output layers **did not help the
direct rule**. Across the full 12 by 12 grid it selected shift 7 for both
layers, the same setting as with one shared rate. It still trails STE with
the same 16 bits per edge by **1.135 percentage points on digits** and
**2.245 on clothing**. Keep the rule experimental.

## Evidence

The [frozen study](protocol.md) ran at
`080ad894e68493b0ec5950538b718f457d893df0`. It has 432 tuning jobs with
one seed and 40 distinct validation jobs, 472 in total with 1,496 recorded
points. [Selections](selected.json) were saved before validation. Training
files only. See [all observations](curve.csv), the [environment](environment.json)
and the [independent report](verify.py), which rebuilds the selections and
every number below from the saved curves. All 222 overlapping observations
from the [joint update study](../p2-levels-20261223/results.md) matched their
scores, counters and bank hashes. Five trajectories repeated in separate
processes matched their bank and model hashes.

Accuracy is mean ± sample SD over five seeds, in percent. Loss is summed
over classes and averaged over examples in integer evaluation units. A pair
of shifts lists hidden then output. A larger shift is a smaller update.

| Arm | Rates | Shifts | MNIST | Loss | Fashion-MNIST | Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Direct pair | shared | 7, 7 | 95.010 ± 0.135 | 13,684 | 79.450 ± 1.337 | 24,479 |
| Direct pair | separate | 7, 7 | 95.010 ± 0.135 | 13,684 | 79.450 ± 1.337 | 24,479 |
| Finite carry | shared | 1, 1 | 96.060 ± 0.260 | 11,988 | 80.340 ± 1.827 | 24,521 |
| Finite carry | separate | 1, 1 | 96.060 ± 0.260 | 11,988 | 80.340 ± 1.827 | 24,521 |
| Joint STE | shared | 1, 1 | 96.280 ± 0.223 | 11,131 | 82.370 ± 1.016 | 21,025 |
| Joint STE | separate | 0, 2 | 96.145 ± 0.202 | 10,805 | 81.695 ± 1.417 | 21,326 |

Rows with equal shifts are the same runs. They are not repeated evidence.

## Paired accuracy contrasts

Differences are percentage points, with descriptive two-sided 95% t
intervals over the five training seeds. No adjustment is made for
exploratory contrasts or repeated use of the same validation split.

| Comparison | MNIST | Fashion-MNIST |
| --- | ---: | ---: |
| Direct pair, separate − shared | 0 (same runs) | 0 (same runs) |
| Direct pair separate − joint STE separate | −1.135 [−1.487, −0.783] | −2.245 [−4.022, −0.468] |
| Direct pair separate − finite carry separate | −1.050 [−1.473, −0.627] | −0.890 [−4.167, +2.387] |
| Joint STE, separate − shared | −0.135 [−0.239, −0.031] | −0.675 [−1.377, +0.027] |
| Direct pair separate − independent finite | −1.300 [−1.680, −0.920] | −3.645 [−4.864, −2.426] |

## Reading the result

The earlier search stopped at shift 7, so the direct rule might have needed
a still smaller step. This grid reaches shift 11 and the choice stays at 7.
On the tuning seed the nearest alternatives were (6, 8) and (6, 9). Neither
an overly large step nor a shared layer rate explains the gap to STE here.

Separate rates lowered the tuning loss for STE but not its validation
accuracy on digits. Its hidden shift of 0 sits on the edge of the grid, so
its best separate setting may lie outside the search. The smaller gap
between the direct rule and STE than in the earlier study comes from that
lower STE score. The direct rule itself did not change.

All arms use 203,264 bytes including deployed trits and update state, plus
203,264 bytes of diagnostic directions. The one-minute host load at job
start ranged from 19.2 to 61.7, so speeds are not reported. These are small
integer classifiers on reused validation splits. No change to the public
EAT-O rule, training checkpoints, inference or GPU paths follows.

## Verification

```sh
python3 docs/experiments/eat-o/p2-layer-rates-20261223/verify.py
```
