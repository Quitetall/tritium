# BitNet vocabulary screening traffic

Run from the repository root in a build slot. Use a local BitNet b1.58
2B4T I2_S GGUF and the pinned six-token acceptance prompt. Keep hidden
states in scratch. The [input metadata](geometry.json) and [trials](traffic.jsonl)
bind the exact table, source model and activation hash. Source was
`f814028d3da4b7fd38e96d0b10b27bb87d5fb08b` plus the two new probes,
with the same file digests as this change. Driver source SHA-256
`a4cfb4dec58d0ecf9b94068c21ea27feb4cd14be4cbf5d31df77692bb9728a72`,
Python SHA-256 `14a7c6391ef9ac3a99d55195dcc7b99503c2979e151bdf5b480834ed77e195fd`.

```sh
cargo build --locked --release -p tritium-benches --example bitnet_head_inputs
RAYON_NUM_THREADS=5 "$EXAMPLES/bitnet_head_inputs" "$MODEL" "$OUT/vectors.bin" >"$OUT/geometry.json"
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  python3 -B benches/oxide-parity/decode/head_traffic.py "$MODEL" "$OUT/vectors.bin" "$OUT/geometry.json" >"$OUT/traffic.jsonl"
```

The 255 CPU hidden vectors use teacher forcing. All rows use the original
FP16 table for the reference scores, with NumPy 2.5.5 and OpenBLAS on
the shared i9-14900K. The candidate score uses per-group affine
quantization. L1 budgets half a step per weight plus slack. L2 stores
an additional upward-rounded FP16 residual norm per group and takes
the smaller radius. Compute the cutoff by scoring 16 provisional rows.
Preserve the same partitions as the 512-thread threshold kernel with
masked tail lanes. Count a full FP16 row for each survivor and cutoff
probe. Logical MB include screening codes and metadata, exclude scratch
and ignore caching. Each record retains the full distribution.

| Bits | Group | Radius | Mean survivors | Worst | Mean MB per step |
|---:|---:|---|---:|---:|---:|
| 4 | 64 | L1 | 2,070 | 41,735 | 195.37 |
| 4 | 128 | L1 | 4,348 | 69,465 | 196.77 |
| 3 | 64 | L1 | 71,091 | 128,256 | 507.72 |
| 3 | 32 | L1 | 47,968 | 120,852 | 409.84 |
| 4 | 64 | L2 | 335 | 5,725 | 196.75 |
| 3 | 64 | L2 | 26,620 | 116,065 | 290.28 |
| 3 | 128 | L2 | 45,098 | 127,557 | 369.50 |
| 2 | 64 | L2 | 122,858 | 128,256 | 741.98 |
| 2 | 32 | L2 | 112,140 | 128,256 | 717.88 |

Keep four bits per code and groups of 64 as the current comparison.
Storing another two bytes per group eliminated most rechecks, but
increased mean logical traffic. The three-bit choices made many more
rows survive. No CPU upper bound was violated. The results depend on
the CPU accumulation order and tie handling. They cannot certify GPU
greedy equivalence, physical traffic, a performance change or an upper
limit on achievable throughput.

The initial probe rejected the partial final 512-row block. The corrected
mask excludes fill entries. The default system BLAS run stopped after
one case to release memory. Its mean retained count differed by one row
over the entire trace. The independent OpenBLAS run completed all nine.
See `bitHiddens1`, `bitTraffic1` through `bitTraffic3` in the local ledger.
