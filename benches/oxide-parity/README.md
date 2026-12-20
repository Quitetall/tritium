# CUDA Oxide parity harness

For the opt-in Qwen4 resident, adaptive MTP and cuTile tests, see
[Ada Qwen4 qualification](qwen4/README.md). The residual experiment below
is independent of that backend.

This isolated Linux experiment compares Tritium's in-place residual addition
with a Rust kernel compiled by NVIDIA CUDA Oxide. Both modules run through
the same CUDA Driver API launcher. Production builds and dispatch are unchanged.

## Reproduce on Ada

Use a clean NVIDIA/cuda-rust checkout at
`6450374d9b346a46c0de11f283ebd4d8db036622`. Set CUDA_RUST to its absolute
path and OUT to an empty build directory outside the repository. Use a CUDA
13 toolkit on PATH, a C++20 compiler, Python 3, and a Rust 1.99.1 toolchain
with rustc-dev, rust-src and llvm-tools. The custom backend uses unstable
compiler interfaces. Confine RUSTC_BOOTSTRAP to the Oxide build.

```bash
export RUSTUP_TOOLCHAIN=1.99.1 CUDA_HOME=/opt/cuda
export CARGO_TARGET_DIR="$OUT/target"
(cd "$CUDA_RUST/cuda-oxide" && cargo oxide setup)
export CUDA_OXIDE_BACKEND="$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/target/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
bash benches/oxide-parity/build.sh "$CUDA_RUST" "$OUT"
bash benches/oxide-parity/run.sh "$OUT"
bash benches/oxide-parity/inspect.sh "$OUT"
```

Use a build slot per local policy. Oxide setup may publish a backend into
the user Cargo cache. A new output directory avoids reusing an old PTX file.
The kernel takes two disjoint device pointers and a nonnegative i32 count.
The caller must supply a one-dimensional grid with signed 32-bit indices.
No framework or model is required.

## Interpretation

The harness checks both kernels against CPU binary32 addition over random
bit patterns and directed cases, including subnormals, overflow, infinities
and signed zero. NaNs compare by classification. The reference input and
guard words must be bit-identical. Zero length skips the launch. Compute
Sanitizer memcheck repeats correctness against the shipping target.

The driver loads PTX before measurement. Timings use CUDA events around
batches of launches on one stream with resident, aligned buffers, 256
threads per block and two discarded warm-up pairs. Each size has 60 pairs,
alternating which kernel runs first. Transfers and initialization are outside
the interval. Timing includes dispatch gaps and repeated accesses can hit L2.
This measures steady-state launch batches, not single-call latency.

Report the median of paired percentage changes, positive when Rust is slower.
The exploratory criterion is a two-sided median interval wholly within ±3%
at every size. The sign-test interval assumes independent pairs. Shared GPU
work can violate this assumption. A successful run means the measurements
completed. Inspect the final column for the separate performance verdict.
Offline ptxas output is a diagnostic and can differ from driver JIT code.
