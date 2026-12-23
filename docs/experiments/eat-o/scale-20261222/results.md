# Matching the scale search across P2 methods

[Protocol](protocol.md) and [environment](environment.json) at
`961e799030ab5eeb4be015204ad2e85c94211274`.
The [237 runs](trials.csv) include all 127 tuning settings and 110
paired evaluations. The [931 snapshots](curve.csv) preserve intermediate
and terminal values. The verifier reconstructed [within-scale choices](selected.json)
and [method choices](by_method.json) and reproduced 33 prior controls.

## Primary comparison

Each method used 42 tuning trials. Seed 101 selected its setting by
squared loss. Each reported accuracy is mean ± sample SD on the same
4,000 validation examples after 20,000 updates with each of five seeds.

| Rule | Selected divisor | Shift | Accuracy % | Loss | Reversals | State bytes | CPU examples/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Finite i16 | 6 | 3 | 96.310 ± 0.207 | 10,478 | 100,956 | 406,528 | 8,836 |
| STE FP32 master | 12 | 4 | 95.540 ± 0.216 | 12,685 | 1,879,438 | 813,056 | 7,301 |
| STE i16 | Adaptive 6–48 | 5 | 95.770 ± 0.255 | 12,045 | 108,524 | 406,552 | 10,725 |

The paired accuracy difference favored finite credit by 0.770 points
[0.576, 0.964] against FP32-master STE and 0.540 [0.356, 0.724] against
i16 STE. Paired loss differences were −2,207 [−2,503, −1,910] and
−1,567 [−1,792, −1,341]. Brackets give descriptive paired 95% t
intervals over five training seeds. The host was shared. CPU speed
is a diagnostic. Each rule carries another 304,896 execution bytes.
The adaptive rule counts 24 extra bytes for calibration and divisor.

## Same-divisor comparisons

Each cell uses the tuning-selected shift for that rule and divisor.

| Scale | Finite i16 % | STE FP32 % | STE i16 % |
|---|---:|---:|---:|
| 6 | 96.310 | 95.685 | 95.930 |
| 9 | 96.080 | 95.545 | 95.835 |
| 12 | 95.670 | 95.540 | 95.645 |
| 18 | 94.895 | 94.925 | 95.020 |
| 24 | 94.085 | 94.085 | 94.030 |
| Adaptive 12–48 | 95.615 | 95.490 | 95.565 |
| Adaptive 6–48 | 95.760 | 95.555 | 95.770 |

The advantage is strongest with a smaller target and coarser effective
output steps. At 6 the accuracy gaps were +0.625 points [0.462, 0.788]
and +0.380 [0.168, 0.592]. Here the i16 STE control had fewer reversals
(74,655) and higher diagnostic speed (13,011 examples/s). At 18 it also
led on accuracy. At 24 finite credit and FP32-master STE tied.
All 12–48 controllers reached 12. With 6–48, finite credit converged
to 10 or 11. A fixed divisor of 6 outperformed the controller for finite
credit. This is evidence for the effect of scale, with no advantage
established for automatic scale learning.

The split was reused across experiments. No interval accounts for this
reuse or the entire model search. These results cannot establish an
official test score, a general superiority claim or a GPU training result.
Freeze the selected configurations before any independent test.
Local evidence lives in `keep/oxide-complete-1222`, under `scaleTests`,
`scaleStudy`, `scale1/`, `verify_scale.py` and `scaleAudit2`. The first
audit was requested before the last run completed and produced no result.
