# CUDA Oxide parity harness

For the opt-in Qwen4 resident, adaptive MTP and cuTile tests, see
[Ada Qwen4 qualification](qwen4/README.md). The residual experiment below
is independent of that backend.

The [decode and training checks](decode/README.md#decode-and-training-comparisons)
use the same Rust driver as residual addition, [EAT-O](eat/README.md)
and [packed GEMV](gemv/README.md). Each compares two trusted PTX images
with independent CPU Rust arithmetic. The residual controls are the general
and packed decode modules. The candidate is the standalone residual kernel.
The driver records BLAKE3 digests and registers for each loaded entry.
Use only trusted device code. The benchmark deliberately loads external PTX.

## Reproduce on Ada

Use a clean NVIDIA/cuda-rust checkout at
`6450374d9b346a46c0de11f283ebd4d8db036622`. Set CUDA_RUST to its absolute
path and OUT to an empty build directory outside the repository. Use a CUDA
13 toolkit on PATH, Python 3 and a Rust 1.99.1 toolchain
with rustc-dev, rust-src and llvm-tools. The custom backend uses unstable
compiler interfaces. Confine RUSTC_BOOTSTRAP to the Oxide build.

```bash
export CUDA_HOME=/opt/cuda
export TRITIUM_CUDA_IMAGES="${XDG_DATA_HOME:-$HOME/.local/share}/tritium/sm_89"
(cd "$CUDA_RUST/cuda-oxide" && RUSTUP_TOOLCHAIN=1.99.1 cargo oxide setup)
export CUDA_OXIDE_BACKEND="$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/target/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
bash benches/oxide-parity/build.sh "$CUDA_RUST" "$OUT"
bash benches/oxide-parity/run.sh "$OUT"
bash benches/oxide-parity/inspect.sh "$OUT"
```

First install the [matching bundle](../../crates/tritium-cuda-kernels/README.md).
The build and inspection steps are offline. The run scripts require a free
device, a CUDA driver and Compute Sanitizer. Use a build slot per local policy. Oxide setup may publish a backend into
the user Cargo cache. A new output directory avoids reusing an old PTX file.
The kernel takes two disjoint device pointers and a nonnegative i32 count.
The caller must supply a one-dimensional grid with signed 32-bit indices.
The driver builds as the `oxide_parity` example in `tritium-cuda`. No model files are required.

## Interpretation

The harness checks both kernels against CPU binary32 addition over random
bit patterns and directed cases, including subnormals, overflow, infinities
and signed zero. NaNs compare by classification. The reference input and
guard words must be bit-identical. Zero length skips the launch. Compute
Sanitizer memcheck and synccheck repeat correctness for each pair.

The driver loads PTX before measurement. Timings use CUDA events around
batches of launches on one stream with resident, aligned buffers, 256
threads per block and two discarded warm-up pairs. Each size has 60 pairs,
alternating which kernel runs first. Transfers and initialization are outside
the interval. Timing includes dispatch gaps and repeated accesses can hit L2.
This measures steady-state launch batches, not single-call latency.

Report the median of paired percentage changes, positive when the candidate is slower.
The new CSV column is `reference_us`. Historical `nvcc_us` records remain
readable with their original label. Do not pool different control types.
The exploratory criterion is a two-sided median interval wholly within ±3%
at every size. The sign-test interval assumes independent pairs. Shared GPU
work can violate this assumption. A successful run means the measurements
completed. Inspect the final column for the separate performance verdict.
Offline ptxas output is a diagnostic and can differ from driver JIT code.
