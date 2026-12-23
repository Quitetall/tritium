# Two-plane signal precision results

The [protocol](protocol.md) at `a1a06f01cd2b4c9b37519dee70df0c98fb4d6a6e`
produced [114 trials](trials.csv) and [482 evaluations](curve.csv). The
[environment](environment.json) pins the datasets, executable and host.
The [selected shifts](selected.json) minimize tuning loss. Each accuracy
is the mean and sample SD over the five held-out seeds. Loss is per example
in the original integer logit units. Time is training only on a shared CPU.

| Two-plane rule | Shift | Accuracy % | Loss | Reversals | CPU examples/s |
|---|---:|---:|---:|---:|---:|
| Finite | 4 | 94.085 ± 0.188 | 15,049 | 585,931 | 5,499 |
| STE, FP32 master | 4 | 94.085 ± 0.188 | 15,153 | 3,088,204 | 5,803 |
| STE, i16 | 5 | 94.030 ± 0.159 | 15,087 | 303,339 | 9,266 |
| A8 | 4 | 94.085 ± 0.188 | 15,049 | 585,931 | 4,850 |
| A4 | 5 | 92.785 ± 0.292 | 16,207 | 564,812 | 5,362 |
| E8 | 5 | 93.835 ± 0.161 | 15,287 | 261,803 | 5,209 |
| E4 | 4 | 93.895 ± 0.054 | 15,140 | 603,312 | 5,593 |
| A8 + E8 | 5 | 93.835 ± 0.161 | 15,287 | 261,803 | 4,624 |
| A4 + E4 | 5 | 92.750 ± 0.098 | 16,309 | 582,109 | 5,232 |
| Learned divisor | 4 | 95.615 ± 0.134 | 11,889 | 259,030 | 6,556 |
| Learned divisor, A8 + E8 | 4 | 95.615 ± 0.177 | 11,866 | 261,289 | 5,939 |
| Hysteresis | 4 | 93.940 ± 0.072 | 14,996 | 330,972 | 5,221 |
| Hysteresis, A8 + E8 | 4 | 93.975 ± 0.154 | 15,014 | 327,906 | 4,654 |

The single-plane carry reproduced 92.050 ± 0.136%. All four controls
matched the preceding experiment's evaluation hashes and terminal
transition counters for every seed. A8 changed zero training activations
in the selected five runs. A4 changed about 1.11 million activations
per run. Reducing the signed error to E4 zeroed 64,155 nonzero signals
on average. A larger transition threshold reduced reversals while the
paired accuracy change was −0.145 percentage points [−0.349, +0.059].

The learned divisor improved accuracy by 1.530 points [1.382, 1.678]
against the finite control and 1.530 [1.153, 1.907] against the original
FP32 STE control. These are descriptive paired 95% t intervals without a
multiple-comparison adjustment. Every learned divisor reached 12, the
lower limit. The result may come from the changed training target and
effective step size. The STE controls used 24 throughout. A direct
optimizer comparison needs the same scale search on all three methods.

Full P2 execution arrays cost 304,896 bytes in this harness, including
a cached combined numerator. Optimizer payload is 406,528 bytes with
i16 evidence or 813,056 with floating masters. Adaptation adds 24 bytes
for two i64 sums and the selected denominator. These are numeric payload
sizes excluding instrumentation, struct padding, allocation overhead and
temporary activations. Signal quantization here changes values and uses
wide arithmetic. It supplies no packed activation storage result.

The local evidence directory `keep/oxide-complete-1222` includes
`signalStudy.sh`, `signal1/`, `signalAudit.sh` and `verify_signal.py`.
The separate verifier checked every parameter choice and repeated control.
Both training examples passed 47 tests in total. These results use a
repeated MNIST validation split and do not qualify device or production
training performance.
