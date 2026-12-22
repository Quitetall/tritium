# Single-token packed TQ2_0 GEMV

This standalone RTX 4090 benchmark compares the shipping
`tq2_0_add_mpgemm_tiled_i8_scaled` kernel at M=1 with a CUDA Oxide
implementation. Both read Tritium's 66-byte blocks directly. Each group
of 256 trits uses 64 packed bytes and a two-byte scale slot. This path
uses the separate row scale and activation scale. We count the full
storage footprint, including the two unused bytes per group. No unpacked
matrix is written. Inline PTX implements signed dp4a and warp reduction.

## Running

Follow the [common build instructions](../README.md) in a build slot.
Compare the production TQ2 module with the standalone packed GEMV kernel
and an independent Rust streaming-read control. Both image families target
sm_89. Each timed read has one checksum per warp. The driver checks the
complete final checksum against host XORs and repeats the read during
sanitizer runs.

```sh
bash benches/oxide-parity/gemv/run.sh "$OUT" 8 4 1
```

The last arguments select warps per block for both kernels.
Save the CSV and logs before repeating a configuration.

## Measurement

The CPU generates legal packed bytes independently of the GPU decoder
and sums signed int8 products in i32. Both device outputs must match
every reference float bit on the first matrix of each shape, with intact
guards. Fifteen shapes include partial rows and partial blocks. Timed
matrices have full blocks. Across a batch we cycle through distinct
matrices totaling at least 256 MiB, keeping activations and scales resident.
The read control streams the same allocation in 16-byte loads and writes
one XOR checksum per warp. Its throughput counts input bytes only.

After three warm-ups, 60 CUDA event triples rotate through all six orderings.
Positive paired time change means the standalone candidate took longer. Intervals invert a
two-sided sign test assuming independent observations. Repeated runs on
a shared GPU can be correlated. Bandwidth is packed bytes per matrix
divided by median time, normalized to the measured read control. It
describes useful storage throughput and is not a hardware counter.
The two-byte scale slot means a payload-only rate is 64/66 of that value.

These trials exclude activation quantization, model loading, host transfers,
sampling and framework dispatch. The implementation is experimental and
does not change the production inference path.

## BitNet 2B4T graph

Use the [full graph harness](../decode/README.md) with the complete image
bundle. Measure prefill and 255 decode steps separately. Preserve
teacher-forced logit digests and the greedy sequence against both the
untuned configuration and the Transformers reference. Report the first
divergence independently of any agreement between device variants.

For the CPU comparison, build Microsoft's BitNet at
`0b341e582afbf9e1011f24744b554c96a3477eb5` with its pinned llama.cpp
submodule, clang, GGML_NATIVE and the llama-bench target. Compile bitnet.cpp
as C++17 against the submodule's include and ggml/include directories.
Link libllama, libggml and libggml-base from the build's bin directory.
Run with the same MODEL as its only argument and feed the six prompt IDs
then the 256 greedy IDs from tools/reference/bitnet_accept.json as
whitespace-separated integers on stdin. It uses 14 CPU threads and prints
the number of equal positions per generation. Divergence limits comparisons
between runtimes even on the same file.
