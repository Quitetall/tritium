# BitNet screening with one residual bound per row

An approximate vocabulary score is useful when its error bound excludes
most rows before exact FP16 rescoring. The first [traffic study](../head-20261222/README.md)
found that an extra FP16 error bound per group saved too few rechecks
to cover its own cost. Here, groups share a bound over a larger span.
The original FP16 table remains the authority for every decision.

Use the same 255 teacher-forced CPU vectors, original GGUF, exact cutoff
probes and accounting as the first study. For a span of columns store
the Euclidean norm of the actual reconstruction error plus 0.00005
times the sum of both weight norms. Compute this in FP64 and round
upwards to FP32. Multiply by the span's activation norm and add the
products to the center with 1e-25 absolute slack. Cauchy–Schwarz bounds
the exact-arithmetic error. The CPU comparisons check the finite
implementation on this trace. They cannot certify a device bound.

- **Affine** uses two FP16 endpoints per group.
- **Peak** uses one FP16 scale set from the maximum absolute value.
- **Least** alternates signed codes and least-squares fitting for five
  code assignments, initialized with the smaller of the maximum and
  2.5 times the root mean square. The first scale divides this by the
  maximum positive code.
- **Offset** uses the same iteration with half-integer codes instead.
  On an all-zero group the decoded group is zero.

Each candidate also pays four bytes per residual span. All logical
byte counts include the 16 FP16 cutoff probes and all surviving rows.
These calculations exclude caching, the common activation, scratch and
alignment padding. An implementation that pads metadata will read more.

## Observations

[Every record](traffic.jsonl) contains 255 retained counts. No bound
misses or greedy disagreements appeared in 2,027,727,360 row comparisons
across 62 layouts. The table shows selected results. MB are decimal.

| Bits | Fit | Group | Bound span | Median retained | p95 retained | Mean MB/step |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Affine | 64 | 64 | 39 | 1,577 | 207.00 |
| 4 | Affine | 64 | 2560 | 51 | 2,260 | 187.45 |
| 4 | Affine | 128 | 2560 | 169 | 4,984 | 179.92 |
| 4 | Offset | 128 | 2560 | 504 | 8,148 | 178.58 |
| 4 | Least | 128 | 2560 | 481 | 8,381 | 178.66 |
| 4 | Least | 2560 | 2560 | 977 | 11,877 | 179.77 |
| 4 | Peak | 2560 | 2560 | 19,877 | 72,260 | 296.99 |
| 3 | Offset | 32 | 2560 | 13,439 | 67,149 | 254.88 |

The minimum mean estimate was 8.59% below the first study's 195.37 MB.
The best three-bit scheme cost 254.88 MB. Across this trace, spending
more on affine endpoints may be useful for tail latency. The single
scale per row is also worth testing because it can postpone applying
the scale until after reduction. No inference speed or SOTA claim.

## Reproduce

Base `0164e36b492e42f76db42476f26f52b4fa17a361` plus
`benches/oxide-parity/decode/head_residual.py`, SHA-256
`278ab5057af1a029a0ed3a5f6f32a17aa9a6d9bc43b7f9615f255ad3dfec5aba`.
Use the [previous input recipe](../head-20261222/README.md) in a slot
on CPU. The original run used NumPy 2.5.5 and OpenBLAS on the i9-14900K.

```sh
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  python3 -B benches/oxide-parity/decode/head_residual.py \
  "$MODEL" "$OUT/vectors.bin" "$OUT/geometry.json" > "$OUT/residual.jsonl"
```

The first attempt completed the small fixtures, then failed to find
the external time utility. The next attempt timed out after 1,850
seconds with 42 complete trials. The continuation rechecked all source
and input identities, repeated the last complete configuration exactly
and added the remaining 20. The independent audit verified the original
prefix, all 15,810 counts, byte budgets and the exact grid. Local ledger
entries are resStudy1 through resStudy3 and resAudit.
