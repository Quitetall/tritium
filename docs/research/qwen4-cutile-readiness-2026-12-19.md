# Qwen4 on Ada: where Rust cuTile fits (2026-12-19)

**Supported target; execution, parity and speed UNKNOWN.** Try cuTile on
one regular projection. Prefer Oxide for a literal port of warp-level decode.
No builds, JIT, GPU runs or changes to dispatch in this investigation.

## Target and tools

NVIDIA lists the [RTX 4090 at compute capability 8.9](https://developer.nvidia.com/cuda/gpus).
At [the parity harness pin](../../benches/oxide-parity/README.md), CUDA Rust
`6450374d9b346a46c0de11f283ebd4d8db036622`, the [target checker](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/cutile-ir/src/requirements.rs#L104-L158)
accepts `sm_89` from Tile IR 13.2. FP4 and block-scaled MMA require
`sm_100+`; the catalog's NVFP4 MoE is not an Ada ternary kernel.
See the [feature matrix](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/README.md#L85-L133).

Local read-only probes: `nvcc --version` and `tileiras --version` in
`/opt/cuda/bin` both reported **13.5.79**; `tileiras --help` lists `sm_89`, and
`tileiras --list-versions` lists 13.1 through 13.5. Both
`rustup run 1.98.0 rustc --version` and `rustup run 1.99.1 rustc --version`
matched their pins. Keep [cuTile's stable workspace](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/rust-toolchain.toml)
separate from [Oxide's backend environment](../../benches/oxide-parity/device.sh#L5-L11).

## Exactness against the historical CUDA implementation

The links below pin the controls used for this comparison. The
[replacement map](../experiments/cuda/ada-replacements-20261224/README.md)
connects them to the [Rust resident kernels](../../crates/tritium-cuda-kernels/device/qwen4_resident.rs),
[SALT](../../crates/tritium-cuda-kernels/device/salt.rs) and
[MTP](../../crates/tritium-cuda-kernels/device/qwen4.rs).

- **Q8_0 first:** For [q4r_gemv_q8_warp](https://github.com/Quitetall/tritium/blob/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels/qwen4_resident.cu#L1090-L1114),
  keep FP32 activations. Each logical lane visits chunks `lane + 32j`.
  [Sign-extend 16 codes](https://github.com/Quitetall/tritium/blob/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels/qwen4_resident.cu#L387-L416), chain 16
  FP32 FMAs from zero, then FMA the partial with the FP16 scale shared by
  two chunks. Scaling each weight first changes the rounding.
- **BF16:** [dot8](https://github.com/Quitetall/tritium/blob/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels/qwen4_resident.cu#L46-L65) widens weights
  and chains eight FP32 FMAs. Preserve the [split stores and epilogue](https://github.com/Quitetall/tritium/blob/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels/qwen4_resident.cu#L471-L505).
  Rounding activations to BF16 for MMA is a different experiment.
- **P2 routed experts:** The [target prepack](../adr/0197-qwen4-local-expert-prepack.md)
  uses two B3 planes per 256 columns. The [SALT stream](https://github.com/Quitetall/tritium/blob/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels/salt_v2.cu#L955-L1027)
  consumes 13 words per plane, splits word 6 at the 128-trit scale boundary
  and skips four padding positions in word 12. The [MTP draft](https://github.com/Quitetall/tritium/blob/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels/qwen4_mtp.cuh#L30-L65)
  instead reads two D2 planes or BF16 directly. Do not time a dense
  expansion or substitute one representation for the other.

Tile IR [leaves reduction order to the implementation](https://docs.nvidia.com/cuda/tile-ir/latest/sections/operations.html#cuda-tile-reduce).
Repeatability does not imply parity with [Tritium's XOR tree](https://github.com/Quitetall/tritium/blob/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels/qwen4_resident.cu#L20-L26).
For lane-zero output, test a tile of 32 logical partials with explicit
[FP32 FMA and sub-tile extraction](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/cutile-book/reference/dsl-api.md#L554-L681):
add lower and upper halves at widths 16, 8, 4, 2, 1 in sequence.
[Oxide exposes XOR shuffle directly](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cuda-oxide/crates/cuda-device/src/warp.rs#L395-L426).
Inspect generated code for contraction and spills; neither path proves equality.

## Proposed comparison

1. Emit [compile-only Tile IR](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/cutile-book/guide/jit-compilation.md#L356-L388)
   with `KernelCompiler` targeting `sm_89`, then [assemble a cubin](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/cutile-compiler/src/cuda_tile_runtime_utils.rs#L803-L828).
   This does not warm the launcher. The [existing Oxide MoE pilot](../../benches/oxide-parity/decode/README.md#L149-L165)
   covers neither resident GEMVs nor SALT; implement the same Q8 entry for both.
2. Compare each against NVCC on identical resident bytes, rows, tails and
   strides. Check output bits, guards and memcheck before timing. For graph
   trials borrow the [owner's stream](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/cutile-book/guide/interoperability.md#L225-L259)
   and [allocations](https://github.com/NVIDIA/cuda-rust/blob/6450374d9b346a46c0de11f283ebd4d8db036622/cutile-rs/cutile/src/tensor.rs#L1216-L1265); enforce lifetimes
   and non-aliasing through replay. Prewarm each specialization outside capture.
3. Use [paired CUDA events](../../benches/oxide-parity/README.md#L31-L51), reporting decode and
   multi-row prefill separately, plus cold compilation and graph setup.
   Only advance a bit-matching candidate to [paired model runs](qwen4-native-mtp-2026-12-19.md#reproduction)
   with fixed model, prompts and speculation policy. Check target hidden-state
   hashes, token IDs including stop and consumed position; exclude contention.
   A kernel win alone is not a model throughput or release result.
