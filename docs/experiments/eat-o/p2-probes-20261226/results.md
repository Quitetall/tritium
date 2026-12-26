# Loss beyond a flat activation

The direct rule improved when it could score a change beyond the first
weight level. **Probe3 gained 0.745 percentage points on MNIST and
1.795 on Fashion-MNIST** over the same rule with adjacent credit.
Neither it nor probe8 beat the matched STE mean. Retain the direct rule
as research. No change to the public EAT-O update follows.

The [protocol](protocol.md) and implementation were frozen at
`bb7e0fbc9ffb5e6ffc96c53d4e67a914c47fdfe4`. Each edge still moves by
at most one integer level. When that step leaves an activation unchanged,
a probe can use the loss change at the nearest reachable activation
boundary divided by its distance. This supplies directional evidence
without storing a latent weight or using an STE.

## Results

Accuracy is mean ± sample SD in percent over five training seeds.
Loss is the per-image sum of squared errors in integer evaluation
units. The model has 101,632 edges and starts from the same ternary
initialization in every arm. We trained for 20,000 examples per seed.
The 4,000 validation images in each dataset come from a previously
used training split. No official test examples were read.

| Rule | MNIST | Loss | Fashion-MNIST | Loss | Median examples/s, digits / clothing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct pair | 95.010 ± 0.135 | 13,684.3 | 79.450 ± 1.337 | 24,479.3 | 8,140 / 6,129 |
| Probe1 | 95.010 ± 0.135 | 13,684.3 | 79.450 ± 1.337 | 24,479.3 | 6,174 / 5,838 |
| Probe3 | 95.755 ± 0.183 | 12,260.1 | 81.245 ± 1.041 | 22,323.8 | 5,306 / 3,259 |
| Probe8 | 95.675 ± 0.204 | 12,162.7 | 81.960 ± 0.579 | 21,745.6 | 5,547 / 2,447 |
| Finite carry | 96.060 ± 0.260 | 11,988.5 | 80.340 ± 1.827 | 24,520.6 | 5,979 / 5,085 |
| Joint STE | 96.280 ± 0.223 | 11,131.3 | 82.370 ± 1.016 | 21,024.6 | 6,623 / 4,773 |

The [tuning grid](curve.csv) selected [hidden shift 7](selected.json)
with output shift 7 for every direct arm. The optimum was inside the
grid. Fixed and tuned comparisons therefore use the same runs. The
latent controls used the prior tied setting (1, 1). Probe1 matched the
original pair on every recorded score, bank, model and movement counter.
Its extra calculations and instrumentation also cost time. Rates include
the diagnostics and exclude evaluation and restart. The shared CPU had
one-minute load averages of 57.8 to 85.9 at launch. Treat rates as
descriptive only.

### Paired differences

Entries are accuracy differences in percentage points with descriptive
95% Student intervals over paired training seeds. These intervals
exclude sampling uncertainty on new images. Probe3 minus probe1 was
the primary comparison. The secondary comparisons are exploratory.

| Contrast | MNIST | Fashion-MNIST |
| --- | ---: | ---: |
| Probe3 − probe1 | +0.745 [+0.552, +0.938] | +1.795 [+0.692, +2.898] |
| Probe8 − probe1 | +0.665 [+0.487, +0.843] | +2.510 [+0.686, +4.334] |
| Probe1 − STE | −1.270 [−1.613, −0.927] | −2.920 [−4.189, −1.651] |
| Probe3 − STE | −0.525 [−0.834, −0.216] | −1.125 [−1.655, −0.595] |
| Probe8 − STE | −0.605 [−0.938, −0.272] | −0.410 [−1.472, +0.652] |
| Probe1 − carry | −1.050 [−1.473, −0.627] | −0.890 [−4.167, +2.387] |
| Probe3 − carry | −0.305 [−0.733, +0.123] | +0.905 [−1.821, +3.631] |
| Probe8 − carry | −0.385 [−0.767, −0.003] | +1.620 [−1.029, +4.269] |

## What changed

The improvement was visible by update 5,000. Probe3 averaged 92.710%
on digits and 78.245% on clothing there, versus 91.170% and 75.035%
with adjacent credit. It gained on all five seeds in both datasets by
the end. Probe8 had slightly lower mean digit accuracy than probe3 and
higher mean clothing accuracy. The interval against STE on clothing
is too wide to establish equivalence.

A reversal here changes the direction of movement of the combined
weight since its last transition. Each pair below lists digits and
clothing in that order. Transition and reversal counts are means per
run. The final column pools hidden transitions over the five seeds.

| Rule | Total transitions | Weight reversals | Trit reversals | Triggered from distance > 1 |
| --- | ---: | ---: | ---: | ---: |
| Direct pair / probe1 | 272,842 / 446,864 | 141,373 / 248,306 | 222,407 / 383,170 | 0% / 0% |
| Probe3 | 263,186 / 456,107 | 129,088 / 239,143 | 212,641 / 392,720 | 29.0% / 28.7% |
| Probe8 | 259,369 / 448,364 | 126,283 / 234,972 | 208,101 / 383,346 | 30.5% / 31.3% |
| Finite carry | 1,049,992 / 1,487,902 | 789,274 / 1,175,483 | 1,141,728 / 1,643,458 | — |
| Joint STE | 664,175 / 890,921 | 499,080 / 713,721 | 705,497 / 948,913 | — |

On clothing, probe3 reduced weight reversals even as trit reversals
rose. A one-level carry can reverse the fine trit without reversing
the weight. The trigger fractions describe the final observation
that crossed threshold. They cannot attribute the whole move to it.
For probe8, only 28,780 of 1,007,331 hidden moves on digits and
91,186 of 1,795,075 on clothing were triggered beyond distance three.
The longer probes also discarded more small credits in rounding.

Each arm used **203,264 persistent bytes** for the model and optimizer.
Direct arms pack the level and two counters into 16 bits. Carry and STE
use a signed latent value instead. The two trit direction arrays and
one weight direction array add 304,896 diagnostic bytes. Five histograms
of eight u64 values add 320 diagnostic bytes plus scalar counters.
None participates in the update. These totals exclude input data,
activations, evaluation, restart copies and allocator overhead.

## Recheck

Run `python3 -B docs/experiments/eat-o/p2-probes-20261226/verify.py`
from the repository root to reconstruct the comparison from the
[444 observations](curve.csv), [environment](environment.json) and
prior controls. There were 48 tuning jobs and 60 validation jobs.
Four additional fresh processes reproduced the selected direct models
on clothing seed 5. The 272 overlapping observations matched the
[layer-rate study](../p2-layer-rates-20261223/results.md), including
the adjacent replay. Raw records and commands are in the project
artifact directory `keep/eat-finite-probes-1226`. The runner rejected
an incomplete grid in a negative test. All 112 training launches
completed. The findings apply to this small CPU classifier only.
