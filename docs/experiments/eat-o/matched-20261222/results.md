# Matched P2 training controls

At commit `3e73d62257895c6d943a0c181d3f23f0ae4bd7e1`, the
[protocol and commands](protocol.md) produced [92 trials](trials.csv)
and [376 saved evaluation summaries](curve.csv). See the [environment](environment.json)
for hashes and versions. Accuracy is the mean and sample SD across
seeds 1 through 5. Execution bytes count model arrays, including a
one-byte combined numerator per weight in the plane harness. State
counts all per-weight optimizer banks. Neither includes training
scratch, per-coordinate diagnostic history or allocator overhead.

| Rule | Selected parameter | Accuracy % | Mean loss | Execution bytes | State bytes | CPU examples/s |
|---|---:|---:|---:|---:|---:|---:|
| Original P1 STE carry | 4 | 92.050 ± 0.136 | 19,813 | 101,632 | 406,528 | 7,004 |
| P1 finite | 4 | 92.025 ± 0.248 | 19,972 | 203,264 | 203,264 | 7,887 |
| P2 output, finite | 5 | 93.125 ± 0.127 | 17,134 | 204,544 | 205,824 | 7,898 |
| P2 output, FP32 STE | 4 | 93.160 ± 0.128 | 17,149 | 204,544 | 411,648 | 8,042 |
| Full P2, finite | 4 | 94.085 ± 0.188 | 15,049 | 304,896 | 406,528 | 5,873 |
| Full P2, FP32 STE | 4 | 94.085 ± 0.188 | 15,153 | 304,896 | 813,056 | 5,142 |
| Full P2, i16 STE | 5 | 94.030 ± 0.159 | 15,087 | 304,896 | 406,528 | 8,687 |
| Full P2, teacher hints | 4 | 93.790 ± 0.128 | 15,320 | 304,896 | 406,528 | 4,304 |
| Int8 shift rule | 3 | 94.665 ± 0.202 | 10,959 | 101,632 | 0 | 21,933 |
| Continuous FP32 SGD | 6 | 96.180 ± 0.208 | 9,583 | 406,528 | 0 | 20,360 |

## Interpretation

The finite P2 rule tied FP32-master STE on **mean** accuracy. The
paired 95% interval for the difference is [−0.414, +0.414] percentage
points. Loss differed by −104 [−376, +167]. These intervals leave
room for meaningful differences. This is not an equivalence test.

Integer credit used half the per-weight optimizer bytes of the FP32
masters and had 585,931 reversals against 3,088,204 on average. However,
using the same i16 evidence with STE had only 303,339 reversals and
was faster in this shared-host run. Its accuracy difference from finite
credit was small. The finite minus i16 STE difference was +0.055 points
[−0.291, +0.401]. The i16 state and retention policy explain much of the
apparent efficiency advantage. Prefer finite credit when avoiding a
surrogate derivative itself matters. The output-only comparison likewise
showed no clear accuracy lead (−0.035 [−0.227, +0.157] points).

Teacher hints cost an extra 406,528 bytes in parameters and a separate
20,000-example fit, averaging 1.005 s before student training. This
arm lost 0.295 points against plain P2. Its reported student throughput
includes teacher inference. Reject this particular mixture and teacher.

The int8 shift rule and continuous model both exceeded the ternary
accuracy with less combined model and state memory in this harness.
Neither deploys ternary trits. The int8 arm changes many weights by
multiple quanta and the continuous arm has no discrete transitions.
Their counters cannot be ranked directly against trit flips. The int8
comparison is an adaptation of NITI and does not reproduce its network
or complete numerical pipeline.

The shared CPU, differing code paths and small reused MNIST validation
set limit inference. All speed figures are diagnostic. The four repeated
control arms matched the preceding study in every evaluation and final
counter. All plane models had identical initial weight hashes for each
seed. The local archive `/mnt/4tb/artifacts/Tritium/keep/oxide-complete-1222`
includes `matchedStudy.sh`, `matched1/`, `matchedAudit.sh` and
`verify_matched.py`. Scoped Clippy originally flagged fixed chunk loops.
The corrected examples passed 43 tests and scoped Clippy.
