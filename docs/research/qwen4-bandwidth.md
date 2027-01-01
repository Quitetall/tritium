# Paper IV · Bandwidth experiments on the 35B A3B decoder

Follow [the GPU feedback study](qwen4-feedback.md) and
[ADR 0213](../adr/0213-qwen4-bandwidth.md). Local RTX 4090,
Qwen4-35B-A3B P2 + Q8 + T2/B3. Development runs only. Each arm
loads the model separately. The device is shared with desktop clients,
with other builds and file cache effects. A rate applies to that prompt
and launch order. No inference about an engine ranking follows.

## Method and controls

Use the artifact directory Tritium/keep/q4-bandwidth as A. Job scripts
have matching logs and exit statuses. arms.sh uses the same guarded
GPU lease as the preceding study. Source db546fc5 corresponds to the
first diagnostic built over ad61f34d. See trial.log for the binary
SHA-256. Reproduce with the release qwen4-long build of the ignored
qwen4_practical feedback_parity test, QKV_PHASES=1 and the environment
in env.sh. Use the original pinned checkpoint and prepack.

The short prompt is [760, 6511, 314, 9338, 369]. Text uses the first
256 tokens of the serving engine contract. Each row starts with a
128-token exhaustive generation that warms the PLE row cache. Time the
next two independent greedy generations after prefill, dividing 127
by the wall time in seconds. No EOS stopping. Compare all IDs and the
BLAKE3 hash of the following full FP32 logits against both the local
and original exhaustive arm. Times exclude reloads and prefill.

For attribution, profile four separate steps after resetting the model
and feeding the same prompt. Report median CUDA event times in ms for
hyper-connections and DeltaNet projections on the short prompt.
Instrumentation changes scheduling and always uses an exhaustive head.
Do not subtract these figures from CUDA graph wall times.

## Table Q · First pass

Run python -B "$A/results.py" trial. Paired rows means two output rows
per warp. HC denotes the hyper-connection down projection. All rows
except the first two use the indicated changes on top of tight screening.

| Screen | Paired rows | Short tok/s | Text tok/s | HC ms | DeltaNet ms |
|---|---|---|---|---:|---:|
| Exhaustive | None | 157.73, 157.96 | 145.54, 145.97 | 1.551 | 1.510 |
| Tight | None | 166.92, 166.96 | 153.21, 152.68 | 1.504 | 1.482 |
| Parallel | None | 171.86, 172.93 | 157.62, 157.31 | 1.511 | 1.484 |
| Tight | HC | 166.29, 166.20 | 150.56, 150.60 | 1.534 | 1.498 |
| Tight | DeltaNet | 92.97, 93.16 | 88.29, 88.36 | 1.650 | 6.040 |
| Tight | Both | 94.17, 93.82 | 88.90, 88.70 | 1.592 | 6.003 |
| Parallel | Both | 95.43, 95.39 | 89.96, 90.15 | 1.589 | 6.013 |

All first-pass outputs and continuation hashes matched. Screening refined
3.1875 and 5 rows on average across the separate 16-step samples. Overall decode improved when only the cutoff schedule changed.
No separate cutoff timing was collected. CPU screen check
(scripts/qwen4-screen-check.py) retained 96 winners with 2455 of 12288
rows recomputed under tight bounds. No claim of universal equivalence.

The paired HC kernel uses 17 blocks instead of 33 per stream for 260
rows, reducing repeated input, branch and normalization reads. It
still reads every weight. The narrower grid and longer dependency
chains may offset reuse. No measured DRAM byte count is available.

DeltaNet's initial extraction loop generated a 40-byte stack frame
on sm_89. The explicitly unrolled version in 7bb7b6c8 used zero stack
bytes and increased register use from 40 to 44. Neither reported spills.
See regs.log and regs2.log from ptxas -v -arch=sm_89 on the two
qsa_half images. Compiler output describes resource use. It cannot
alone establish why the first implementation lost throughput.

## Table R · Unrolled DeltaNet and alternate head

Run fasttrial.sh for 7bb7b6c8. First paired DeltaNet phase time returned
to 1.529 ms on the short prompt after removing the inner iterator.
The paired path did not clearly beat the single-row projection.
The two parallel-cutoff trials with both pairing switches enabled
recovered from 95 to 172 tokens/s. All outputs and tail hashes matched.

| Screen | Paired rows | Short tok/s | Text tok/s | HC ms | DeltaNet ms |
|---|---|---|---|---:|---:|
| Tight | DeltaNet | 163.06, 162.86 | 150.07, 150.29 | 1.578 | 1.529 |
| Parallel | DeltaNet | 168.58, 169.70 | 155.71, 155.65 | 1.603 | 1.537 |
| Parallel | None | 170.05, 170.51 | 155.89, 156.01 | 1.626 | 1.543 |
| Parallel | HC | 168.29, 170.34 | 157.10, 157.43 | 1.589 | 1.518 |
| Parallel | Both | 172.53, 172.32 | 157.81, 157.88 | 1.530 | 1.498 |
| Tight | None | 165.43, 165.00 | 151.88, 149.70 | 1.569 | 1.515 |

Run oncecases.sh with the device sources in 2847806d. Compute L1 and
L2 once per token in one warp and pass the two floats to every block.
The code still intersects both conservative intervals before exact
refinement. This removes the per-block reduction and barrier but adds
a dependent launch. The early pair was 170.29, 169.42 short and 154.72,
154.63 text. With DeltaNet pairing it was 168.17, 170.44 and 157.69,
157.71. The later parallel control gave 167.27, 167.18 and 152.73,
152.74. Interpret this as order-sensitive pilot evidence.

**Counterexample.** The same build also tried four-wide inline loads
of shared HC activations. Both oh and combo reported
`CUDA_ERROR_ILLEGAL_ADDRESS` at the pre-capture synchronization.
These are failures despite a successful launcher exit. Other arms ran
in separate processes. Restore scalar shared loads and retain the paired
weight reads. Assembly success did not predict runtime safety.

## Table S · Projection geometry

Run geo.sh on da7bc20e. Every arm used the parallel head and the
ordinary down projection. d changes only DeltaNet, u changes only HC
up and g changes both. The suffix gives warps per block. Eight is the
default. Both controls ran on the same executable. All matched the
original exhaustive decisions and next-logit hashes. The first and
last controls differ by more than most candidate effects. Do not
promote a geometry from the best individual trial.

| Arm | Short tok/s | Text tok/s | HC ms | DeltaNet ms |
|---|---|---|---:|---:|
| geo g8 | 167.85, 167.54 | 152.55, 153.71 | 1.648 | 1.541 |
| geo d4 | 167.27, 166.93 | 153.28, 153.30 | 1.644 | 1.548 |
| geo u16 | 169.78, 169.55 | 154.32, 152.63 | 1.699 | 1.585 |
| geo g4 | 166.67, 166.02 | 152.37, 152.72 | 1.716 | 1.566 |
| geo d16 | 171.85, 171.54 | 158.42, 158.57 | 1.538 | 1.505 |
| geo u4 | 172.63, 172.96 | 157.17, 153.62 | 1.531 | 1.488 |
| geo g16 | 169.88, 170.10 | 157.05, 156.85 | 1.553 | 1.521 |
| geo g2 | 167.62, 165.50 | 153.85, 153.44 | 1.673 | 1.528 |
| geo g8 | 171.59, 172.32 | 157.50, 158.03 | 1.518 | 1.494 |

## Table T · Corrected build and first-use comparison

Run retest.sh on 4690c9c8. The paired down projection again reads
scalar activations from shared memory. Both previously failing arms
passed, as did each head control. The once-per-token norm pass does
not show a clear improvement. Prefer parallel for the next evaluation.

| Arm | Short tok/s | Text tok/s | HC ms | DeltaNet ms |
|---|---|---|---:|---:|
| retest oh | 170.80, 171.56 | 157.47, 157.55 | 1.564 | 1.503 |
| retest combo | 172.65, 173.03 | 157.70, 158.14 | 1.516 | 1.501 |
| retest parallel | 173.35, 173.50 | 159.00, 158.71 | 1.509 | 1.488 |
| retest once | 172.86, 171.85 | 157.08, 158.06 | 1.506 | 1.483 |

Run bracket.sh on the same executable. Use the parallel cutoff,
ordinary projections and QKV_FIRST=host. The exhaustive check runs
last. The first number in each pair includes first use of the generated
sequence in that process, the second reuses it. OS page cache remains
uncontrolled. Order is HC up / DeltaNet warps per block.

| Geometry | Short tok/s | Text tok/s | HC ms | DeltaNet ms |
|---|---|---|---:|---:|
| 8 / 8 | 160.78, 173.20 | 148.38, 154.59 | 1.528 | 1.500 |
| 4 / 16 | 154.99, 170.99 | 144.98, 155.87 | 1.584 | 1.519 |
| 4 / 16 | 167.08, 171.10 | 152.32, 157.94 | 1.545 | 1.495 |
| 8 / 8 | 164.39, 171.40 | 141.62, 154.52 | 1.644 | 1.550 |

The 4 / 16 combination averaged 171.05 versus 172.30 warm short
and 156.91 versus 154.56 warm text. Two loads per arm are insufficient
to choose a new default. Preserve all settings as opt-in. For 180 tok/s
the best corrected short trial still needs roughly 0.21 ms saved per
decision. The first-use results argue for also profiling file-backed
input gathering separately.

## Evidence and remaining gates

Run python -B "$A/table.py" trial fasttrial oncecases geo retest bracket
to regenerate table.txt and assert cross-process equality. All 33 passing
runs matched 128 greedy IDs per prompt and both continuation hashes
against the original exhaustive control. Two additional attempts failed
as described above. This is sampled agreement. It cannot establish
universal numerical equivalence. Keep the negative results.

The image builds ptx, ptx3, ptx4 and ptx5 correspond to the original,
unrolled, vector-load and corrected versions. ptx2 and fastbuild waited
for occupied slots and were replaced with one-off builds. The final
16 launches passed ABI and assembly checks for sm_75, sm_80 and sm_89.
Physical runs cover Ada only. safechecks ran CUDA Clippy and 120 passing
tests with two ignored. Scripts record the starting HEAD, which can
precede commits of working changes. Use the revisions above and binary
hashes in each log. Launchers depend on the existing pinned assets,
GPU guards in qwen-ring-0101 and build environment from q4-feedback.

Seven calls to python -B scripts/ada_performance.py probe denied
qualification. The last showed 21463 MiB free, active services and
unrelated GPU clients. Qwen4 180 tok/s and BitNet 800 tok/s remain
open. There is no new BitNet timing. Never pool these diagnostics with
quiet performance evidence or cite them as a Strata comparison.
