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
