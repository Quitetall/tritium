# Selective second-plane training on MNIST

Measured on `02289adfcfb551861453afc5bcecd143adadef4b` using the
[precommitted commands](protocol.md). The [58 trials](trials.csv)
and [244 checkpoints](curve.csv) include every tuning and paired
evaluation. The [environment](environment.json) records input, source,
binary and compiler identities. Accuracy is mean ± sample SD over
the five paired seeds. Timing is diagnostic under shared CPU load.

| Rule | Shift | Accuracy % | Mean loss | Optimizer bytes | Changes | Fine changes | Examples/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| STE i32 carry | 4 | 92.050 ± 0.136 | 19,813 | 406,528 | 2,081,793 | — | 6,141 |
| Integer linear9 | 4 | 92.025 ± 0.248 | 19,972 | 203,264 | 533,356 | — | 8,814 |
| One plane | 4 | 92.025 ± 0.248 | 19,972 | 203,264 | 533,356 | — | 7,315 |
| Output only P2 | 5 | 93.125 ± 0.127 | 17,134 | 205,824 | 325,862 | 10,574 | 8,247 |
| Grow at halfway | 4 | 93.480 ± 0.245 | 15,805 | 406,528 | 856,870 | 298,772 | 6,118 |
| Both planes | 5 | 93.945 ± 0.136 | 15,087 | 406,528 | 476,381 | 171,904 | 4,940 |
| Half fine step | 4 | 94.085 ± 0.188 | 15,049 | 406,528 | 758,024 | 155,972 | 5,701 |

The output projection accounts for 1,280 of 101,632 weights. Giving just
these weights another trit added 2,560 bytes of optimizer state and
improved accuracy by 1.100 ± 0.418 percentage points (95% paired half
width against one plane). The half fine step gained 2.060 ± 0.376 points.
Capacity and selected step sizes differ. These comparisons cannot
establish an advantage over a matched two-plane STE baseline.

Full P2 needs 304,896 bytes of execution state in this harness including
the cached numerator. One plane uses 203,264 and the output-only variant
204,544. Growth starts with the one-plane footprint and reaches full P2
after 10,000 examples on the paired split. Direction diagnostics are
separate. Saturation persists even in the best accuracy arm, with
1,310,043 clipped updates and 3,788,074 nonzero credits rounded to zero
per run on average. The fine step can reduce fine transitions while
increasing total changes at a separately tuned coarse rate.

A separate verifier checked all selections, example counts, bank sizes and
summed per-plane counters. The one-plane arm reproduced linear9's training
statistics and all saved correct and loss counts. Source control and data
checks are in `/mnt/4tb/artifacts/Tritium/keep/oxide-complete-1222` under
`planeStudy.sh`, `planes1/`, `planeAudit.sh` and `verify_planes.py`.
Both Rust examples passed 40 tests. The official test set remains unused.
