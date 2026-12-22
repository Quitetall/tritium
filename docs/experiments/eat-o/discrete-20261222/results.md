# Adjacent integer loss credit nearly matches STE on this validation split

Measured on commit `9de1c72809a4617b438ee068a7f1767383691882` using
the [fixed protocol and commands](protocol.md). All 53 [tuning trials](tune.csv)
and 50 [paired trials](paired.csv) completed. See the [curves](curve.csv)
and [toolchain, hashes and host](environment.json). This is training
research on reused MNIST validation data. Release quality remains unknown.

| Signal and state | Parameter | Accuracy %, mean ± SD | Mean squared-error sum | Changes | Reversals | CPU examples/s |
|---|---:|---:|---:|---:|---:|---:|
| STE, i32 carry | 4 | 92.050 ± 0.136 | 19,813 | 2,081,793 | 1,971,701 | 6,466 |
| STE, half retention | 4 | 92.080 ± 0.164 | 19,734 | 624,362 | 506,519 | 6,462 |
| STE, FP32 master SGD | 4 | 92.025 ± 0.153 | 19,871 | 2,097,203 | 1,986,717 | 5,625 |
| Binary Bop adaptation | 8 | 85.720 ± 1.269 | 32,824 | 119,168 | 104,786 | 3,168 |
| Rounded chord | 5 | 90.710 ± 0.347 | 21,937 | 1,708,527 | 1,578,197 | 1,630 |
| Rounded edge | 6 | 89.595 ± 0.378 | 22,879 | 1,828,199 | 1,729,359 | 1,600 |
| Raw chord | 4 | 91.800 ± 0.253 | 20,218 | 1,336,478 | 1,244,506 | 1,710 |
| Raw edge | 4 | 92.005 ± 0.280 | 19,981 | 1,642,169 | 1,538,313 | 1,750 |
| Raw edge, half retention | 4 | 92.020 ± 0.192 | 19,985 | 534,539 | 424,093 | 1,901 |
| Raw edge, packed | 5 | 91.220 ± 0.307 | 20,626 | 324,824 | 242,798 | 1,761 |

The raw edge rule evaluates adjacent legal trits with integer arithmetic.
It uses no floating master or STE. Its i32 evidence still has latent-weight
semantics. At half retention it trailed FP32 master SGD by 0.005 percentage
points with a paired 95% interval of [−0.342, +0.332]. The loss difference
was +114 [−107, +336]. These data establish neither superiority nor
equivalence. Against STE with the **same** half retention, the raw edge
loss was worse by 252 [90, 413]. Here the pre-division objective helped
much more than switching from chord to edge on rounded outputs.

Halving the residual cut raw-edge reversals by 1,114,220 ± 18,301 (95%
paired half width) with a loss change of +4 ± 82. Most of the stability
gain also appears with STE. Timings include instrumentation under shared
host load, with four workers. The finite comparisons were substantially
slower in this implementation.

Packed state used 203,264 bytes against 406,528 for the other arms.
It saturated 5,903,129 times and rounded away 770,225 nonzero updates
per run on average. Every arm also used 101,632 bytes of execution weights,
813,056 bytes of transient credit and 101,632 bytes of direction tracking.
These counts exclude allocation metadata, examples and temporary forward
values. The two-byte experiment changes several factors at once. Test
range and precision separately before attributing the loss.

## Cross-check

The full-forward oracle covers all coordinates of 80 small randomized
models. The ten carry controls also matched the existing independent
`ternary_carry` example in terminal weights, changes, reversals, accuracy
and loss. The following command was repeated for seeds 1–5 and retention
50 and 100. Hash signed trits as their two's complement bytes with BLAKE3.

```sh
"$EXAMPLES/ternary_carry" --data "$IDX" --seed "$n" --lr 4 --optimizer carry-sgd --keep-pct "$k" --save-trits "$TMPDIR/old-$n-$k.json"
```

The local evidence directory is
`/mnt/4tb/artifacts/Tritium/keep/oxide-complete-1222`. It includes
`eatStudy.sh`, `eat1/`, `carryReplay.sh` and `carryAudit.sh`. The verifier
independently recomputed selection and descriptive intervals. The initial
Clippy pass caught excess method visibility before any training runs.
The corrected examples passed 36 tests and the local fast gate.
