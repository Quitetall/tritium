# Cached SALT projections on Ada

D2 had the lowest median in all 30 P2 cases. Four warps won 18 cases
and eight won 12. Holding all launches at four warps, the sum of
the 30 case medians was 200.036 µs for D2, 228.641 for B3, 232.447
for word-interleaved B3 and 277.669 for paired base nine. That gives D2
a 12.5% time reduction relative to plane-first B3 on this cache-resident
workload. No routing, cache churn from other experts or full decoder is
included. D2 takes 136 bytes per 256 P2 weights with these scales, against
112 bytes for B3, a 21.4% increase. Keep the canonical checkpoint
unchanged. Test the extra traffic on a stream of experts before selecting
a device layout.

## Reproduce

Use the [layout harness](../../../../benches/oxide-parity/salt/README.md)
at `9b32d28cde2fb23ba279916fd889324fd44cfb2f`, following its commands
including the offline oracle. Run the same compare.py command once without
instrumentation in addition to both sanitizer passes. The target was an
RTX 4090, driver 620.85.02, CUDA 13.5, i9-14900K, Rust 1.98.0 on the
host and 1.99.1 for NVIDIA CUDA Oxide at
`6450374d9b346a46c0de11f283ebd4d8db036622`. The PTX SHA-256 was
`73fed03d9be202e72f39c9f9907667d3494e9c9398fa8d7962a5a47f5fd32a8c`.
The oracle executable SHA-256 was
`24663f98216bed736a26e2f03b3169650caac62c0400267a3516ffd11fa4c20b`.
The Qwen4 35B A3B P2 + Q8 mixers weights matched the B3 expert cache
with index SHA-256
`62c4abb1ea0f7894aa3005d409f7467f8b8b34e42d30d2050c91a29f813d23a3`.
See [input slice and expected output hashes](inputs.csv).

Each of the [three functional runs](checks.csv) checked 235 cases in
50 families, at four and eight warps per block, for 1,667,380 output
words per run. Each passed all guard and arithmetic checks, including
synthetic P1 through P4 shapes and 30 real B3 comparisons. P4 has no
corresponding wire format here. The signed DP4A check used integer inputs
and is excluded from the floating-point timings. Both sanitizers reported
zero errors.

## Paired timing

The [900 observations](paired.csv) come from 30 projections using expert
zero at layers 0, 17 and 39, with synthetic FP32 inputs from seed 319.
Each cell below is the median across layers of the faster four- or
eight-warp configuration for that projection. The 30 trial medians use
CUDA event time per graph node in microseconds. Every graph repeated its
projection 64 times. Two warmups preceded rotating, reversed launch orders.
The CSV rounds durations to six decimal places. Run
`python3 -B docs/experiments/salt/layouts-20261223/verify.py` to recompute
the table and fixed-geometry totals. This checks the recorded observations.
Hardware reproduction requires the original model, toolchain and driver.

| Projection | Input rows | B3 | D2 | Interleaved | Base nine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate and up | 1 | 8.176 | 7.376 | 7.984 | 9.165 |
| Gate and up | 2 | 8.688 | 7.999 | 8.528 | 9.440 |
| Gate and up | 3 | 10.080 | 9.590 | 10.718 | 12.400 |
| Gate and up | 4 | 9.264 | 8.912 | 10.046 | 11.096 |
| Gate and up | 8 | 12.528 | 10.095 | 12.926 | 16.989 |
| Down | 1 | 3.184 | 2.880 | 3.080 | 3.472 |
| Down | 2 | 3.328 | 3.054 | 3.245 | 3.648 |
| Down | 3 | 4.368 | 3.520 | 4.411 | 5.520 |
| Down | 4 | 4.528 | 3.739 | 4.608 | 5.656 |
| Down | 8 | 10.495 | 8.344 | 10.614 | 13.280 |

The first attempt found a busy GPU and produced no results. The four
admitted runs detected no competing GPU compute. Host load was high,
with a median of 42.92 during timing. Paired event measurements give
a useful direction for experiments. They cannot establish a serving
speedup or independent performance qualification.
