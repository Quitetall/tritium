# BitNet conditional refinement traffic

## Protocol

The earlier [single-filter study](../head-residual-20261222/README.md)
found that a three-bit screen eliminated too few FP16 rereads. Test a
second, independently bounded dot product using only one or two bits
of the residual per weight. Can the second filter cost less than the
FP16 rereads it avoids?

Use the earlier 255 teacher-forced CPU hidden states, the complete
128,256 by 2,560 FP16 table, the 16 exact threshold probes and the same
FP64 static norm computation with outward FP32 rounding. Encode the
first screen with a fitted half-integer code in groups of 32, 64, 128
or 2,560 for three bits, or 2,560 for four bits. For each, fit the
residual using a one-bit sign with a mean absolute FP16 scale or a
two-bit half-integer code. Test groups of 128 and 2,560. The layout
grid has 20 entries. Keep the initial score of each row for reuse.

Bound the first score with its residual norm as before. Bound the
second with the norm of the exact row minus both predictors, plus
0.00005 times the sum of the three weight norms. Multiply by the input
norm and add 1e-25. Reject a row only when either bound is strictly
below the exact cutoff. Rescore all remaining rows at full precision,
choosing the highest token ID on ties. Evaluate both bounds on every
row in the study, including rows that would have been skipped on the
device. Abort on a nonfinite score, any upper miss or a changed winner.
The trace cannot certify the bound on an arbitrary input or device.

Charge the packed first stage and its scales and FP32 bound on every
row, the same fields of the correction only on survivors, and the
original FP16 weights on 16 threshold probes and all final survivors.
Report worst-case persistent screen bytes and the cost of retaining
one FP32 score per row separately. Logical weight traffic excludes
alignment, cache effects, shared hidden state, scratch traffic, launch
and selection costs. Observe per-position increases as well as means.

Use the [original extraction protocol](../head-20261222/README.md).
Run in a build slot with the pinned GGUF, hidden state file and metadata.

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  python3 -B benches/oxide-parity/decode/head_cascade.py "$MODEL" "$HIDDEN" "$INFO"
```

## Results

Commit `5a26552cc9deb91256e812ec2e6214b094735cfa` produced the
[20 records](traffic.jsonl) with the command above, NumPy 2.5.5 and
the same hashed table and hidden vectors as the preceding study. The
shared CPU run took 1,840 seconds with peak RSS 2,182,932 KiB. The
[summary](summary.csv) includes persistent storage, tail demand and
per-position comparisons. The independent accounting check reproduced
all retained counts that overlap the previous single-filter experiment,
all 5,100 paired read counts, means and upper percentiles. Local evidence
is in cascadeCheck1, cascadeStudy1 and cascadeAudit1.

All 20 variants kept all 255 decisions. No upper-bound miss was observed.
The smallest observed second-stage slack was 2.725 logits. The bytes
below are decimal MB per step. Exact counts exclude the 16 initial probes.

| First bits / group | Correction bits / group | First survivors | Exact survivors | Mean MB | p95 MB | Max MB |
|---|---|---:|---:|---:|---:|---:|
| 3 / 32 | 1 / 2560 | 21,610 | 799 | 155.38 | 187.85 | 263.96 |
| 3 / 64 | 1 / 2560 | 30,797 | 1,596 | 152.19 | 194.30 | 336.70 |
| 3 / 128 | 1 / 2560 | 35,722 | 2,240 | 151.97 | 205.29 | 391.10 |
| 3 / 2560 | 1 / 2560 | 40,387 | 3,401 | 154.56 | 219.02 | 487.87 |
| 4 / 2560 | 2 / 128 | 2,979 | 177 | 167.96 | 178.32 | 218.68 |

The lowest mean is 14.90% below the earlier single-filter minimum
of 178.58 MB. Ten positions still cost more than the earlier minimum
layout on those positions. The 64-column variant used 0.23 MB more
on average, improved p95 by 10.99 MB, and reduced logical reads on
every position. It is a useful candidate for a device implementation.
The best p95 came from four bits plus a two-bit residual. That screen
requires 252,664,320 bytes of additional resident weights compared with
175,710,720 for three bits in groups of 64 plus a one-bit residual.
Each also needs 513,024 bytes to retain one FP32 score per row.

Every refinement lowered logical reads relative to its own first filter
alone on this trace. Both stages may still cost more time than one
filter because unpacking, extra reductions and synchronization are real
work. No GPU selection follows from the CPU accounting.
