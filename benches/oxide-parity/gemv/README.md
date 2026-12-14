# Single-token packed TQ2_0 GEMV

This standalone RTX 4090 benchmark compares the shipping
`tq2_0_add_mpgemm_tiled_i8_scaled` kernel at M=1 with a CUDA Oxide
implementation. Both read Tritium's 66-byte blocks directly. Each group
of 256 trits uses 64 packed bytes and a two-byte scale slot. This path
uses the separate row scale and activation scale. We count the full
storage footprint, including the two unused bytes per group. No unpacked
matrix is written. Inline PTX implements signed dp4a and warp reduction.

## Running

Follow the [Oxide toolchain setup](../README.md) through backend installation.
Set OUT to a fresh empty directory outside the checkout for every build.
The backend's PTX side output can be stale on incremental rebuilds.
From the checkout root in a build slot, run

```sh
bash benches/oxide-parity/device.sh "$CUDA_RUST" "$OUT" gemv "$PWD/benches/oxide-parity/gemv/gemv.rs"
bash benches/oxide-parity/gemv/build.sh "$OUT"
bash benches/oxide-parity/gemv/run.sh "$OUT" 8 4 1
(cd "$OUT" && compute-sanitizer --tool memcheck --error-exitcode 42 ./parity 0 8)
```

The last arguments of run.sh are warps per block for both kernels.
Eight matches Tritium's dispatch. Save warp*.csv and warp*.log before
repeating a configuration. The C++ baseline uses Tritium's compute_75
PTX build and the Rust candidate targets sm_89. Differences include
implementation, target and compiler choices.

## Measurement

The CPU generates legal packed bytes independently of the GPU decoder
and sums signed int8 products in i32. Both device outputs must match
every reference float bit on the first matrix of each shape, with intact
guards. Thirteen shapes include partial rows and partial blocks. Timed
matrices have full blocks. Across a batch we cycle through distinct
matrices totaling at least 256 MiB, keeping activations and scales resident.
The read control streams the same allocation in 16-byte loads and writes
one XOR checksum per warp. Its throughput counts input bytes only.

After three warm-ups, 60 CUDA event triples rotate through all six orderings.
Positive paired time change means Oxide took longer. Intervals invert a
two-sided sign test assuming independent observations. Repeated runs on
a shared GPU can be correlated. Bandwidth is packed bytes per matrix
divided by median time, normalized to the measured read control. It
describes useful storage throughput and is not a hardware counter.
The two-byte scale slot means a payload-only rate is 64/66 of that value.

These trials exclude activation quantization, model loading, host transfers,
sampling and framework dispatch. The implementation is experimental and
does not change the production inference path.
