# Small evidence updates survive more often, with more reversals

Stochastic rounding saved some updates that nearest rounding discarded.
With two tapered bytes per edge it improved mean validation accuracy
on both tasks. The estimates are uncertain and both means still trail
the exact bank. Keep the current optimizer unchanged. The most promising
24-bit control across both tasks remains nearest rounding of the coarse
bank while keeping the fine bank exact.

## Design and controls

The [protocol](protocol.md) was committed before training as
`b73b4f64f08ecedfc99814f653b0e2af95e3c16f`. The CPU runner collected
[650 observations](curve.csv) from 130 runs and recorded the
[environment and input hashes](environment.json). Each arm trained for
20,000 updates per seed and used the same 4,000 validation examples on
each dataset. All 350 observations from the nearest and exact controls
matched the [earlier experiment](../p2-state-20261223/results.md),
including model and bank hashes, accuracy, loss and transition counters.
The stochastic arms matched their respective nearest banks at step zero.
The test splits were never used.

## Primary comparison

Differences are stochastic minus nearest validation accuracy in percentage
points. Brackets show descriptive 95% paired t intervals over five seeds.
They describe this training procedure on the same validation split.
No adjustment was made across exploratory contrasts.

| Tapered 8 on both planes | MNIST | Fashion-MNIST |
| --- | ---: | ---: |
| Accuracy difference | +0.120 [−0.101, +0.341] | +0.620 [−0.373, +1.613] |
| Stochastic minus exact | −0.280 [−0.521, −0.039] | −0.725 [−1.437, −0.013] |
| Nearest updates rounded away | 77.2% | 72.3% |
| Stochastic updates rounded away | 65.8% | 60.6% |
| Mean reversals, nearest → stochastic | 83,562 → 131,351 | 135,339 → 206,692 |
| Mean sign jumps, nearest → stochastic | 5 → 6 | 60 → 47 |
| Mean storage clamps, nearest → stochastic | 143,426 → 614,852 | 301,623 → 720,197 |

The discarded fraction pools updates across both banks and all five
seeds. Its denominator counts only updates that would have changed the
counter before storage. A reversal changes the previous direction of a
trit move on the same edge. A direct jump crosses both thresholds. More
successful small updates can coexist with more oscillation and saturation.
The measurement cannot separate those mechanisms.

## All runs

Accuracy is mean ± sample SD in percent. Loss is mean squared error
summed over classes per example in the original integer units. The final
column reports median training examples per second, digits then clothing.
SR marks stochastic storage. Coarse exact and fine exact name the plane
that keeps all 16 bits.

| Storage | Bytes per edge | MNIST | Loss | Fashion-MNIST | Loss | Examples/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 4 | 96.310 ± 0.207 | 10,478 | 83.095 ± 0.514 | 20,199 | 2,248 / 2,589 |
| Coarse exact | 3 | 96.105 ± 0.264 | 11,125 | 82.450 ± 0.469 | 20,946 | 1,616 / 1,797 |
| Coarse exact SR | 3 | 96.065 ± 0.151 | 10,824 | 82.800 ± 0.884 | 20,365 | 2,165 / 1,536 |
| Fine exact | 3 | 96.190 ± 0.105 | 10,975 | 83.075 ± 0.244 | 20,367 | 1,989 / 1,668 |
| Fine exact SR | 3 | 96.185 ± 0.107 | 10,696 | 82.250 ± 1.264 | 20,972 | 2,015 / 1,410 |
| Tapered 8 | 2 | 95.910 ± 0.194 | 11,710 | 81.750 ± 1.115 | 22,215 | 2,086 / 1,596 |
| Tapered 8 SR | 2 | 96.030 ± 0.143 | 11,158 | 82.370 ± 0.578 | 20,975 | 1,712 / 1,563 |
| Linear 8 | 2 | 95.750 ± 0.218 | 11,767 | 81.925 ± 0.569 | 22,026 | 2,478 / 1,988 |
| Linear 8 SR | 2 | 96.155 ± 0.295 | 10,936 | 82.425 ± 1.215 | 21,048 | 2,278 / 1,701 |
| Wide 8 | 2 | 71.435 ± 5.442 | 50,491 | 53.150 ± 24.446 | 117,301 | 3,383 / 2,148 |
| Wide 8 SR | 2 | 91.765 ± 0.309 | 20,640 | 75.190 ± 2.824 | 29,293 | 2,011 / 1,627 |
| Linear 12 | 3 | 95.880 ± 0.119 | 11,543 | 82.970 ± 0.160 | 20,608 | 2,123 / 1,995 |
| Linear 12 SR | 3 | 96.255 ± 0.132 | 10,560 | 82.820 ± 1.109 | 20,467 | 2,280 / 1,739 |

## What changed

On the previously unstable Fashion-MNIST wide8 seed 5, nearest fell from
2,461 correct at 15,000 steps to 406 at 20,000. SR fell from 3,083 to
2,829. Independent process reruns reproduced all five bank hashes,
model hashes, diagnostics and scores on both arms of this pair and
the seed 1 tapered8 pair on MNIST. The smaller drop is encouraging.
The absolute accuracy gap to the exact bank still rules wide8 out here.

At two bytes, stochastic linear8 recovered 0.405 points on digits
[+0.114, +0.696] and 0.500 on clothing [−0.464, +1.464] over nearest
linear8. It made 596 direct sign jumps per run on clothing versus 50
for exact. SR linear12 was closest to exact on digits, losing 0.055
points [−0.246, +0.136]. Its paired clothing result against exact was
−0.275 [−1.303, +0.753]. No configuration established equivalence
to the exact bank.

The physical model and evidence bytes for 101,632 edges are 203,264,
304,896 or 406,528. Weights are reconstructed from the evidence, with
no separate master array. Each run also allocated 203,264 bytes for
tracking the previous direction of each trit move. These counts exclude
the input data, temporaries and checkpoint copies. The same seed and
global step index the counter-based draws. The CPU timing includes
diagnostics, under one-minute host loads ranging from 15.45 to 70.61.
The results support neither a throughput ranking nor a GPU claim.

## Reproduction

Follow [the training commands](protocol.md#measurement) at the pinned
revision. To verify the published data independently, run from the
updated repository root without downloading the datasets.

```sh
python3 -B docs/experiments/eat-o/p2-state-20261223/verify.py
python3 -B docs/experiments/eat-o/p2-rounding-20261223/verify.py
```

Local command identities in the campaign ledger are srPrecision23,
srRunner23, srFreeze23, srTrain23, srAudit23 and srRepeat23.
The verifier recomputes all paired intervals from the individual rows.
