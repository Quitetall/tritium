# Fewer reversals held up on new seeds. The accuracy lead over STE did not.

The bin rule improved on the earlier direct rule in every new seed on
both official test sets. Compared with joint STE on those same seeds,
it lost **0.513 percentage points on MNIST** and **0.168 points on
Fashion-MNIST**. The clothing interval includes a modest advantage
and a larger regression. The earlier clothing lead persisted for the
five original seeds but failed to replicate for ten additional seeds.

The most consistent advantage was reduced switching. The bin rule made
fewer weight reversals than STE in every new run, averaging 82.46% fewer
on digits and 83.70% fewer on clothing. That alone says little about
energy cost. Each example still requires evidence updates, and accuracy
and loss must be considered alongside movement.

## Design and checks

The [protocol](protocol.md), [runner](../../../../scripts/run-eat-bin-test.py)
and implementation were frozen at
`c389474902d82c20a065b1eb358591322f334764`. Each seed used the same
initial weights and 20,000 sampled updates from training images 0–54,999.
The [validation study](../p2-bin-credit-20261227/results.md) supplied the
shifts. The training phase could only see the four training files in its data folder. The two-stage runner
finished all 120 training jobs, recorded every final model and bank,
then scored each model once on its dataset's 10,000 test images.
A separate NumPy calculation reconstructed the deployed levels from
the 16-bit banks. It matched every integer loss total and all 1,200,000
predictions. The 40 models for seeds 1–5 reproduced the previous
validation model hashes, bank hashes and movement counters.

The [previous transfer study](../transfer-20261222/results.md)
already used the same test images for different optimizers. The new
cohort tests sensitivity to training seeds on these tasks. There is
no claim of general superiority, test-set tuning, or equivalence.

## Primary cohort, seeds 6–15

Accuracy is percent, mean ± sample SD. Loss is mean per-example squared
error summed over classes in integer units. Both direct rules use one
deployed numerator and two evidence counters. The two controls use an
integer latent. All four store exactly 203,264 bytes for weights and
optimizer state. Neither direct rule has a master weight or an STE.

| Method | MNIST | Loss | Fashion-MNIST | Loss |
| --- | ---: | ---: | ---: | ---: |
| Bin | 94.067 ± 0.240 | 13,251.1 | 81.493 ± 0.857 | 22,151.9 |
| Probe8 | 93.827 ± 0.268 | 13,623.0 | 79.886 ± 0.834 | 23,755.1 |
| STE | 94.580 ± 0.230 | 12,479.6 | 81.661 ± 0.391 | 21,837.4 |
| Finite carry | 94.198 ± 0.374 | 13,303.0 | 78.028 ± 0.824 | 25,781.5 |

Differences below are percentage points for bin minus each control.
The paired 95% Student interval across seeds is the primary uncertainty
measure. The interval across images uses the per-image difference in
fraction of correct models. It conditions on these ten trained pairs.
It cannot replace the seed analysis or account for both sources of
variability. These descriptive intervals have no multiplicity adjustment.

| Dataset and control | Paired difference across seeds | Wins / ties / losses | Interval across images |
| --- | ---: | ---: | ---: |
| MNIST · STE | −0.513 [−0.630, −0.396] | 0 / 0 / 10 | [−0.614, −0.412] |
| MNIST · Probe8 | +0.240 [+0.098, +0.382] | 10 / 0 / 0 | [+0.155, +0.325] |
| MNIST · Finite carry | −0.131 [−0.317, +0.055] | 3 / 0 / 7 | [−0.236, −0.026] |
| Fashion · STE | −0.168 [−0.621, +0.285] | 3 / 0 / 7 | [−0.309, −0.027] |
| Fashion · Probe8 | +1.607 [+1.207, +2.007] | 10 / 0 / 0 | [+1.434, +1.780] |
| Fashion · Finite carry | +3.465 [+2.847, +4.083] | 10 / 0 / 0 | [+3.204, +3.726] |

### Movement and CPU cost

Counts are means per run. The two values are MNIST and Fashion-MNIST.
Reversing direction in the combined numerator is counted separately
from reversals of its two trits. Each run starts with an empty direction
history. Each speed is the median over seeds, including instrumentation
and excluding evaluation and restart. Host load at training start ranged
from 65.96 to 79.29. This shared CPU study cannot establish a speedup.

| Method | Weight transitions | Weight reversals | Trit reversals | Examples/s |
| --- | ---: | ---: | ---: | ---: |
| Bin | 194,128.7 / 252,294.5 | 86,035.1 / 115,970.5 | 142,003.7 / 185,863.0 | 9,527 / 7,004 |
| Probe8 | 259,662.4 / 450,685.2 | 126,224.5 / 236,830.1 | 208,096.1 / 386,055.8 | 4,733 / 3,475 |
| STE | 654,439.8 / 888,396.5 | 490,508.6 / 711,683.3 | 694,735.0 / 946,595.3 | 6,733 / 7,250 |
| Finite carry | 1,035,772.9 / 1,511,949.5 | 778,008.8 / 1,193,814.9 | 1,126,652.1 / 1,669,618.4 | 6,586 / 7,963 |

## Replication controls, seeds 1–5

The same five training seeds as validation gave the following test results.
The direction of the clothing comparison changes when moving to the new
seeds. Pooling both cohorts would obscure that difference.

| Method | MNIST | Loss | Fashion-MNIST | Loss |
| --- | ---: | ---: | ---: | ---: |
| Bin | 94.174 ± 0.092 | 13,198.4 | 81.720 ± 0.905 | 21,578.3 |
| Probe8 | 94.004 ± 0.104 | 13,446.5 | 80.738 ± 0.454 | 22,569.1 |
| STE | 94.632 ± 0.132 | 12,336.5 | 81.074 ± 1.488 | 21,847.5 |
| Finite carry | 94.336 ± 0.219 | 13,325.1 | 79.036 ± 1.542 | 25,310.0 |

Against STE, bin lost all five digit pairs and won all five clothing
pairs. The paired differences were −0.458 [−0.693, −0.223] and
+0.646 [−0.175, +1.467] respectively. The positive clothing mean alone
would have overstated confidence in the validation result.

## Reproduce

Use the [commands in the protocol](protocol.md) at the recorded source.
The [trial records](trials.csv) include every score, digest and training
counter. The [paired image counts](hits.csv) retain the joint distribution
of correct decisions across seeds. The [environment](environment.json)
records the exact split, program and model inventory hashes and the
training-to-scoring boundary.

Run `python3 -I -B docs/experiments/eat-o/p2-bin-test-20261227/verify.py`
from the repository root. It recomputes the comparisons, paired differences,
both intervals, movement and throughput, including the controls omitted
from the summary. Raw banks, deployment copies, predictions and commands
are retained in the Tritium artifact store at `keep/eat-p2-bin-test-1227`.
No change to the public EAT-O update follows from this result.
