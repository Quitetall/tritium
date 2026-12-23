# Joint evidence for adjacent two-plane changes

The two-counter direct rule lost **1.270 percentage points on digits**
and **2.920 on clothing** against STE with the same 16 bits per edge.
It made fewer changes and reversals. A single finite-credit accumulator
came closer to STE, but its integer value still acts as a fixed-point
master. The strongest mean accuracy on both tasks came from the existing
independent-plane finite rule. Keep these alternatives experimental.

## Evidence

The [frozen study](protocol.md) ran at
`b0391f1396c1929f6f324b8cf8de52ec63fbe3ad`. Every arm had eight shift
trials on the same MNIST tuning split. [Selections](selected.json)
were saved before validation. Five paired seeds on each dataset then
used the same examples and initialization. The experiment used training
files only. See [all 592 observations](curve.csv), [environment](environment.json)
and the [independent report](verify.py). All 129 overlapping controls
from the scale study matched their model hashes, scores and losses.
The finite baseline also matched all 50 P2 state measurements for
the two validation datasets. Replays of five selected runs matched
all scores, counters, model digests and bank digests.

Accuracy is mean ± sample SD over seeds, in percent. Loss is summed
over classes and averaged over examples in integer evaluation units.
The last two columns give digit and clothing values in order. Throughput
is median training examples/s on a shared CPU. The one-minute host load
at trial start ranged from 23.23 to 54.94. Run duration and reversal
counts are diagnostics. Treat the absolute rates cautiously.

| Arm | Shift | MNIST | Loss | Fashion-MNIST | Loss | Examples/s | Mean trit reversals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct pair | 7 | 95.010 ± 0.135 | 13,684 | 79.450 ± 1.337 | 24,479 | 7,636 / 10,414 | 222,407 / 383,170 |
| Pair with decay | 5 | 90.205 ± 2.766 | 20,602 | 64.540 ± 5.870 | 38,594 | 9,528 / 17,601 | 1,609,890 / 1,699,591 |
| Pair with competition | 5 | 90.495 ± 0.968 | 20,510 | 58.210 ± 6.687 | 42,711 | 8,769 / 14,362 | 1,330,005 / 1,515,868 |
| Finite carry | 1 | 96.060 ± 0.260 | 11,988 | 80.340 ± 1.827 | 24,521 | 4,423 / 4,550 | 1,141,728 / 1,643,458 |
| Joint STE | 1 | 96.280 ± 0.223 | 11,131 | 82.370 ± 1.016 | 21,025 | 4,950 / 4,450 | 705,497 / 948,913 |
| Independent finite | 3 | 96.310 ± 0.207 | 10,478 | 83.095 ± 0.514 | 20,199 | 5,825 / 4,558 | 100,956 / 162,867 |
| Independent i16 STE | 4 | 95.930 ± 0.183 | 11,958 | 82.850 ± 0.981 | 21,368 | 7,588 / 5,065 | 74,655 / 95,444 |
| FP32 master STE | 4 | 95.685 ± 0.111 | 12,572 | 82.005 ± 1.220 | 22,572 | 5,514 / 3,329 | 969,371 / 1,371,373 |

## Paired accuracy contrasts

Differences are percentage points, with descriptive two-sided 95% t
intervals over the five training seeds. No adjustment is made for
exploratory contrasts or repeated use of the same validation split.

| Comparison | MNIST | Fashion-MNIST |
| --- | ---: | ---: |
| Direct pair − joint STE | −1.270 [−1.613, −0.927] | −2.920 [−4.189, −1.651] |
| Finite carry − joint STE | −0.220 [−0.396, −0.044] | −2.030 [−4.973, +0.913] |
| Direct pair − finite carry | −1.050 [−1.473, −0.627] | −0.890 [−4.167, +2.387] |
| Joint STE − independent finite | −0.030 [−0.265, +0.205] | −0.725 [−1.797, +0.347] |
| Direct pair − independent finite | −1.300 [−1.680, −0.920] | −3.645 [−4.864, −2.426] |

The direct pair selected shift 7, the smallest update in the search.
Both counter decay and clearing opposing credit selected shift 5.
At their selected rates these variants made many more transitions
and lost accuracy. The interventions and rates changed together.
A smaller step or a different retention policy remains untested here.

## Transition and memory accounting

The direct pair took 272,842 and 446,864 one-level steps per run on
average. It never skipped a level. Of these steps 54,385 and 91,608
changed both trits. The fine trit reverses sign across a carry boundary
even when q continues in one direction. Joint STE made 664,175 and
890,921 steps, skipping levels in 1,416 and 5,524 of them. Finite
carry made 1,049,992 and 1,487,902 steps with 1,476 and 7,852 skips.
These are movements in the combined numerator. The raw trit counts
appear separately in the curve data.

The five joint arms use 203,264 bytes including all deployed levels
and update state. The independent finite rule needs 406,528 bytes
when [reconstructed from two counters](../compact-20261222/README.md).
The original control harness uses another 304,896 bytes to cache two
trit arrays and their effective numerator. The FP32 master needs
813,056 bytes plus that cache. All runs separately use 203,264 bytes
of diagnostic directions. These totals exclude input data, activation
scratch, restart copies and allocator overhead. The exact gain for each
candidate applies to one coordinate at the current forward pass.
Simultaneous updates can increase loss.

The joint STE result on MNIST is close to the finite baseline and
uses half the storage. That does not establish equivalence or a
general advantage for either method. The clothing results measure
transfer of settings. No changes to the public EAT-O carry rule,
training checkpoints or inference follow from this experiment.

## Verification

The [training commands](protocol.md#selection-and-measurement) use
the implementation in the frozen revision. To reproduce the tables
from the saved measurements alone, run

```sh
python3 -B docs/experiments/eat-o/p2-levels-20261223/verify.py
```

The local ledger records lvlBuild23, lvlFreeze23, lvlTrain23,
lvlAudit23 and lvlRepeat23. The 60 example tests included exhaustive
16-bit code checks, integer gains against full recomputation,
counter reset and byte-only resume for all five joint rules.
