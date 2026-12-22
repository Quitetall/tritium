# Tritium CUDA kernels

This workspace crate owns the CUDA Oxide device sources and the build-time
image validation used by tritium-cuda. Its host library builds without a GPU
or Rust compiler internals. Device crates are compiled out of tree because
the Oxide backend requires a specific compiler. Existing parity harnesses
link to these sources.

## Build all fourteen images

Use Linux x86-64, CUDA 13, NVIDIA/cuda-rust at
6450374d9b346a46c0de11f283ebd4d8db036622 and Rust 1.99.1 with rustc-dev,
rust-src and llvm-tools. Run cargo oxide setup in the checkout's cuda-oxide
directory. Set CUDA_RUST to the checkout and OUT to a fresh external
directory. Run the commands below from the Tritium root in a build slot.

```bash
export CUDA_OXIDE_BACKEND="$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/target/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
bash crates/tritium-cuda-kernels/build-images.sh "$CUDA_RUST" "$OUT"
source "$OUT/images/env.sh"
cargo test --locked -p tritium-cuda --features cuda --lib -- --test-threads=1
cargo test --locked -p tritium-cuda --features cuda --test salt_v2_stream --test salt_v2_g64 --test salt_v2_warp --test semantic_packed -- --test-threads=1
```

The build helper emits sm_89 PTX with implicit FMA disabled and publishes
the fourteen environment settings only after all builds succeed. The consumer
checks every selected digest against its ABI pin. Unset variables retain
NVCC defaults. Other backend modules still need the CUDA toolkit. The
device-loss qualification feature deliberately uses the special NVCC
SALT image containing its test-only fault injector.
The Rust BitNet pilot uses DP4A, so its decode timing is independent
of IMMA tuning.

| Source | Opt-in variable | Coverage |
|---|---|---|
| eat.rs | TRITIUM_EAT_OXIDE_PTX | Resident EAT-O validation and residual update |
| train.rs | TRITIUM_TRAIN_OXIDE_PTX | Resident training operations |
| qtea.rs | TRITIUM_QTEA_OXIDE_PTX | QTEA projections |
| semantic.rs | TRITIUM_SEMANTIC_OXIDE_PTX | Resident decoder, attention, mixer, packed operations and basis transforms |
| tq.rs | TRITIUM_TQ_OXIDE_PTX | TQ2, TQ1, TB1 and legacy SALT |
| imma.rs | TRITIUM_IMMA_OXIDE_PTX | Activation quantization and ahead-of-time integer MMA |
| salt.rs | TRITIUM_SALT_OXIDE_PTX | Exact, tiled, warp, stream, expert and gather operations |
| salt_mma.rs | TRITIUM_SALT_MMA_OXIDE_PTX | FP16 and three-limb integer tensor cores and split-K reduction |
| deltanet.rs | TRITIUM_DELTANET_OXIDE_PTX | Single-step and batched DeltaNet recurrence |
| qwen4_moe.rs | TRITIUM_QWEN4_MOE_OXIDE_PTX | Expert routing, SwiGLU and combination |
| qwen35_decode.rs | TRITIUM_QWEN35_OXIDE_PTX | Attention, convolution, DeltaNet preparation, basis, projection and sampling |
| qwen4_resident.rs | TRITIUM_QWEN4_OXIDE_PTX | Resident execution including sparse attention, hyperconnections, expert grouping and low-rank corrections |
| dflash.rs | TRITIUM_DFLASH_OXIDE_PTX | Draft attention, W4/W8 tensor cores, grouped convolution and selection |
| decode.sh | TRITIUM_GEMV_PILOT_PTX | BitNet pilot, enabled at runtime with TRITIUM_GEMV_PILOT=rust |

The SALT MMA activation layouts are private to each image. Never mix a
split stage from one compiler with a consumer from another. Both TB1 entry
points share the same signed-bit decoder in Rust. Their names preserve the
existing ABI, without a distinct LUT optimization. Correctness tests do
not establish performance parity. See the [parity harness](../../benches/oxide-parity/decode/README.md)
for the other optional images and validation commands.

## Resident models and tuning

See [resident parity](../../benches/oxide-parity/resident/README.md) for the
Qwen and DFlash comparisons. The Rust IMMA image contains an anchor and
seven additional warp layouts generated from one const-generic kernel.
The tuner checks candidates against the host reference before timing
them. The cache key includes the PTX digest, architecture, driver and
shape bucket. A hit skips building the reference. No NVRTC compilation
is needed for this path. This tunes batched integer matrix multiplication,
independently of the single-token BitNet graph.

The [Ada serving experiment](../../benches/oxide-parity/qwen4/README.md)
uses a separate 49-entry overlay selected by TRITIUM_QWEN4_SERVING_PTX.
The 33-entry TRITIUM_QWEN4_OXIDE_PTX remains the resident base. With both
set, the overlay handles the shared hot kernels and draft operations, and
the base supplies QSA and low-rank kernels. Without the overlay the Rust
base uses the NVCC draft module only when attaching MTP. Leave both unset
for the NVCC baseline. The two images have separate digest checks.

## NVCC-free migration gate

Run in a build slot from the workspace root on Linux with strace and
the generated env.sh above. Also select the separately pinned Ada
serving overlay described above. The gate traces the real release build,
forces the CUDA build script to rerun and rejects NVCC execution and
check-only stubs. Run `just nvcc-free` for the Rust-only target. It
intentionally fails while any required module still calls compile_ptx.
The first remaining blocker is the eager, batch, paged and tree decode
module. The existence of a Rust single-token graph does not cover it.

`just nvcc-free compat` accepts one external legacy decode PTX. It is
a compiler-free consumer build and still depends on C++ kernel code.
Generate this input separately on the producer with CUDA 13.5.79
and the matching decode.cu source. Both source and PTX hashes are
checked. Keep artifacts outside the repository.

```bash
nvcc -ptx crates/tritium-cuda/kernels/decode.cu -o "$OUT/decode-compat.ptx" \
  -gencode arch=compute_75,code=compute_75 -O3 --fmad=false -DTRITIUM_GEMV_PILOT
export TRITIUM_DECODE_COMPAT_PTX="$OUT/decode-compat.ptx"
export TRITIUM_QWEN4_SERVING_PTX="$SERVING/qwen4_oxide.ptx"
just nvcc-free compat
bash tools/nvcc_free_rejections.sh
TRITIUM_NVCC_FREE=compat cargo test --locked --release -p tritium-cuda \
  --features cuda --lib -- --test-threads=1 resident_eat salt_v2_cuda_
```

Unset TRITIUM_DECODE_COMPAT_PTX for ordinary builds. The gate covers
the CUDA library build. Driver availability, runtime NVRTC, model quality
and the device-loss fault injector require separate checks.
