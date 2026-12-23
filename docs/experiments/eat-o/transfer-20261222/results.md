# Frozen MNIST and Fashion-MNIST evaluation

The [protocol](protocol.md) at `d0da1f7b1bc890151357aecec3a4e4bcff9b346b`
selected seven methods before running on either test set. The
[70 trial records](trials.csv) include all final weight identities.
See [environment](environment.json) for dataset, executable and machine
identities. Every run trained on the first 55,000 training records for
20,000 sampled updates. Each final model was scored once on all 10,000
test records for its dataset. All 35 digit models reproduced the prior
validation weight hashes, optimizer counts and transition counters.

## Results

Mean test accuracy ± sample SD in percent over seeds 1–5. Loss is mean
per-example squared error in the integer evaluation units.

| Frozen rule | MNIST % | Loss | Fashion-MNIST % | Loss |
|---|---:|---:|---:|---:|
| Finite P2, 6 | 94.646 ± 0.139 | 11,798 | 81.920 ± 0.333 | 21,033 |
| STE FP32, 12 | 93.754 ± 0.162 | 14,084 | 79.470 ± 1.621 | 24,312 |
| STE i16, adaptive | 93.934 ± 0.229 | 13,477 | 81.776 ± 0.515 | 21,568 |
| STE FP32, 6 | 93.848 ± 0.129 | 13,942 | 80.800 ± 1.233 | 23,408 |
| STE i16, 6 | 94.254 ± 0.092 | 13,285 | 81.610 ± 1.191 | 22,196 |
| Continuous FP32 SGD | 94.808 ± 0.260 | 10,686 | 78.854 ± 1.263 | 24,092 |
| Int8 shift control | 92.742 ± 0.386 | 12,429 | 76.256 ± 1.294 | 23,573 |

Finite P2 minus control, in percentage points. Descriptive paired 95%
t intervals use the five training seeds and the same test set.

| Comparison | MNIST | Fashion-MNIST |
|---|---:|---:|
| Selected FP32 STE | +0.892 [0.724, 1.060] | +2.450 [0.780, 4.120] |
| Selected i16 STE | +0.712 [0.486, 0.938] | +0.144 [−0.325, 0.613] |
| Same scale FP32 STE | +0.798 [0.490, 1.106] | +1.120 [−0.040, 2.280] |
| Same scale i16 STE | +0.392 [0.122, 0.662] | +0.310 [−0.854, 1.474] |
| Continuous SGD | −0.162 [−0.484, 0.160] | +3.066 [1.535, 4.597] |
| Int8 shift control | +1.904 [1.457, 2.351] | +5.664 [3.933, 7.395] |

## Tradeoffs

The finite update improved MNIST accuracy against both selected STE
methods. On clothing images the interval against same-state STE included
zero. With the same output divisor of 6, i16 STE made fewer reversals
on both datasets. Continuous training had the lowest digit loss. The
controls used settings chosen on digits. Clothing results measure transfer
of training settings, with fresh training, and do not measure tuned
Fashion-MNIST performance.

| Rule | State bytes | Execution bytes | MNIST examples/s | Fashion examples/s | Mean reversals on digits / clothing |
|---|---:|---:|---:|---:|---:|
| Finite P2, 6 | 406,528 | 304,896 | 8,480 | 6,380 | 100,956 / 162,867 |
| STE FP32, 12 | 813,056 | 304,896 | 6,980 | 5,186 | 1,879,438 / 2,829,518 |
| STE i16, adaptive | 406,552 | 304,896 | 10,147 | 6,091 | 108,524 / 249,534 |
| STE FP32, 6 | 813,056 | 304,896 | 8,248 | 5,414 | 969,371 / 1,371,373 |
| STE i16, 6 | 406,528 | 304,896 | 13,040 | 7,604 | 74,655 / 95,444 |
| Continuous FP32 SGD | 0 | 406,528 | 21,421 | 20,407 | Inapplicable |
| Int8 shift control | 0 | 101,632 | 23,767 | 21,886 | Different update units |

State counts the optimizer's numeric payload. Execution includes the
cached one-byte numerator for P2, with trits stored unpacked. Diagnostic
history, allocator overhead and activation scratch are separate. A packed
deployment estimate would give different totals. Throughput is measured
on the shared CPU and excludes evaluation. No kernel qualification or
broad training advantage follows from this small network. The public
EAT-O optimizer uses a separate, fixed residual rule.

The raw execution records, exact run scripts, starts and outcomes are in
`keep/oxide-complete-1222` under `transferStudy`, `transfer1/`,
`transferAudit` and `verify_transfer.py`. All 49 example tests passed.
The checker reconstructed all model identities and recomputed the paired
statistics. Keep these test scores out of any future tuning selection.
