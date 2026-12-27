# Direct two-plane loss averaged over an activation bin

The direct bin rule made fewer reversals on both datasets. Its accuracy
depended on the dataset and the update size. At the **same shifts** as
the previous radius-eight probe, it gained **0.930 percentage points on
Fashion-MNIST** and lost **0.520 points on MNIST**. Both differences
held in all five seeds. Retaining excess credit after a transition gave
mixed results.

The [protocol](protocol.md), implementation and schedule were frozen
at `396c0c7a54a256839b3222cbaaf62f58f9de1bd6`. The four direct
arms share a 16-bit word per edge, with no latent master or STE. They
update at most one level at a time. The bin rule averages the finite
loss of that step over possible hidden sums in the same quantization
bin. It changes the credit estimate. The deployed integer forward pass
is unchanged.

## Validation

We trained a 784–128–10 classifier for 20,000 sampled examples per seed
and scored 4,000 previously used validation images from each training
file. The [training inputs](environment.json) exclude test images.
Accuracy is mean ± sample SD in percent. Loss is the average per-image
sum of integer squared errors over ten classes.

| Rule | Hidden, output shifts | MNIST | Loss | Fashion-MNIST | Loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Probe8 | 7, 7 | 95.675 ± 0.204 | 12,162.7 | 81.960 ± 0.579 | 21,745.6 |
| Probe8 with retention | 7, 7 | 95.865 ± 0.058 | 12,112.2 | 81.555 ± 1.074 | 22,457.3 |
| Bin | 7, 7 | 95.155 ± 0.152 | 13,213.1 | 82.890 ± 0.246 | 21,115.1 |
| Bin with retention | 7, 7 | 95.040 ± 0.234 | 13,286.9 | 82.990 ± 0.481 | 20,959.9 |
| Bin | 6, 7 | 95.855 ± 0.144 | 11,808.7 | 82.960 ± 0.756 | 20,712.6 |
| Bin with retention | 6, 7 | 95.920 ± 0.048 | 11,768.7 | 82.885 ± 0.641 | 20,650.9 |
| Finite carry | 1, 1 | 96.060 ± 0.260 | 11,988.5 | 80.340 ± 1.827 | 24,520.6 |
| Joint STE | 1, 1 | 96.280 ± 0.223 | 11,131.3 | 82.370 ± 1.016 | 21,024.6 |

The [MNIST tuning split](selected.json) selected hidden shift 6 for
both bin rules and 7 for both probe rules. Neither was a boundary.
At shift 6 the bin rule roughly doubles the evidence increment before
integer rounding. On digits, 33.72% of its nonzero directional signals
rounded to zero, down from 47.04% at shift 7. Hidden transitions rose
from 56,021 to 139,760 per run. Both mechanisms change with the shift.

## Paired comparisons

Values are accuracy differences in percentage points and descriptive
two-sided 95% Student intervals over five paired seeds. The interaction
subtracts the effect of retention on probe8 from its effect on bin at
fixed shifts. The first row was the primary contrast. No adjustment
for multiple comparisons or for reused images is included.

| Difference | MNIST | Fashion-MNIST |
| --- | ---: | ---: |
| Bin − probe8 at (7, 7) | −0.520 [−0.756, −0.284] | +0.930 [+0.018, +1.842] |
| Retention on bin at (7, 7) | −0.115 [−0.434, +0.204] | +0.100 [−0.413, +0.613] |
| Retention on probe8 at (7, 7) | +0.190 [−0.064, +0.444] | −0.405 [−2.114, +1.304] |
| Retention interaction | −0.305 [−0.553, −0.057] | +0.505 [−1.335, +2.345] |
| Selected probe8 − STE | −0.605 [−0.938, −0.272] | −0.410 [−1.472, +0.652] |
| Selected probe8 with retention − STE | −0.415 [−0.735, −0.095] | −0.815 [−2.219, +0.589] |
| Selected bin − STE | −0.425 [−0.797, −0.053] | +0.590 [+0.151, +1.029] |
| Selected bin with retention − STE | −0.360 [−0.629, −0.091] | +0.515 [−0.055, +1.085] |

Selected bin without retention beat STE in all five clothing runs.
On digits it lost four times and tied once, on seed 4.
At 5,000 steps bin still trailed STE on clothing
(79.295% versus 79.730%). Its mean first exceeded STE at the 10,000-step
observation (81.720% versus 81.465%). Compare the
[complete trajectories](curve.csv) before interpreting the last point.
The same validation images have informed earlier studies. A separate
frozen comparison is needed to assess transfer.

## Movement and cost

Each pair gives digits then clothing. Counts are means rounded to the
nearest whole event. A weight reversal changes the last direction of the
combined numerator. Trit reversals include balanced carries. Rates are
median examples/s including diagnostics but excluding evaluation and
restart. Start load ranged from 66.1 to 84.9 on a shared i9-14900K.
The probe arms also compute distance histograms. Rates are descriptive.

| Rule and hidden shift | Transitions | Weight reversals | Trit reversals | Examples/s |
| --- | ---: | ---: | ---: | ---: |
| Probe8 7 | 259,369 / 448,364 | 126,283 / 234,972 | 208,101 / 383,346 | 5,823 / 4,574 |
| Probe8 with retention 7 | 260,233 / 451,353 | 126,488 / 236,728 | 208,560 / 385,950 | 5,577 / 4,742 |
| Bin 7 | 111,367 / 119,104 | 46,044 / 50,328 | 72,697 / 75,308 | 11,864 / 7,271 |
| Bin with retention 7 | 111,447 / 118,060 | 45,952 / 49,612 | 72,553 / 74,230 | 7,705 / 5,823 |
| Bin 6 | 194,078 / 251,459 | 86,074 / 114,854 | 142,226 / 184,553 | 12,168 / 8,256 |
| Bin with retention 6 | 195,125 / 255,555 | 86,699 / 116,834 | 143,098 / 187,928 | 11,593 / 7,523 |
| Carry 1 | 1,049,992 / 1,487,902 | 789,274 / 1,175,483 | 1,141,728 / 1,643,458 | 8,120 / 8,152 |
| STE 1 | 664,175 / 890,921 | 499,080 / 713,721 | 705,497 / 948,913 | 7,622 / 7,890 |

All six rules used **203,264 bytes** of persistent model and optimizer
state for 101,632 edges. The controls encode a fixed-point latent in
the same space. Diagnostic direction arrays used another 304,896 bytes.
The five histograms add 320 bytes, plus scalar counters. These figures
exclude transient inputs, activations, restart copies and evaluation.
Retention did not consistently reduce reversals. Keep the simpler bin
rule as a research candidate. There is no change to public EAT-O,
SALT serialization, CUDA dispatch or the checkpoint contract.

## Reproduce

Run the commands in the [protocol](protocol.md) at the frozen commit.
From the repository root, independently check the stored results with
`python3 -I -B docs/experiments/eat-o/p2-bin-credit-20261227/verify.py`.
The 48 tuning and 80 validation jobs produced 544 observations.
All 186 overlapping observations matched the prior study. Four additional
fresh processes repeated the selected clothing runs with identical
model and bank hashes, scores and counters. The 132 commands, raw logs,
inputs and verifier records are under `keep/eat-p2-bin-credit-1227`
in the Tritium artifact store.
