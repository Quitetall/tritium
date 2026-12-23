# Tritium CUDA kernels

This workspace crate owns the CUDA Oxide device sources and the build-time
image validation used by tritium-cuda. Its host library builds without a GPU
or Rust compiler internals. Device crates are compiled out of tree because
the Oxide backend requires a specific compiler. Existing parity harnesses
link to these sources.

## Independent launch inventory

`launches.txt` records the device declarations, including argument names,
order, pointer mutability and scalar widths. The production builder and
installer check this contract against both the Rust source and emitted PTX.
The PTX check distinguishes pointer parameters from same-width scalars.
Only an explicit, reviewed ABI change should update the inventory. Recheck
all raw launch sites and their fixtures when a parameter changes.

```sh
python3 -B crates/tritium-cuda-kernels/launch_abi.py "$IMAGES" --target sm_89
python3 -B -m pytest -q scripts/tests/test_cuda_launch_abi.py
```

The signature audit includes the fault-injection image without invoking
any driver functions. Numeric conformance, memory checks, hardware
qualification and source-pinned digest checks are independent obligations.
The 110-entry general decode comparison derives its fixtures from the
Rust declarations and accepts a separately supplied reference image.

## Default selection on Ada

A native Linux x86-64 CUDA build on a host reporting only compute capability 8.9
uses the installed CUDA Rust bundle. A missing or mismatched image
fails the build. Select the NVCC reference with
`TRITIUM_CUDA_BACKEND=nvcc` and clear per-image overrides. On mixed,
undetected or non-Ada hosts the ordinary build retains the reference
backend. A build for a different target can set `CUDA_COMPUTE_CAP=89`
or `TRITIUM_CUDA_BACKEND=rust`. Rebuild when moving a Cargo cache
between machines. Detection happens at build time. Explicit PTX overrides
continue to select a separate comparison configuration.

Install the prepared images with `just install-ada "$OUT/images"` in
a build slot before exporting any overrides. This validates the images
using a release build with the qualification feature, then publishes
an immutable directory under `$XDG_DATA_HOME/tritium` (default
`~/.local/share/tritium`) and switches the sm_89 symlink. Set
`TRITIUM_CUDA_IMAGES` to an absolute images directory for a private
installation. Rust-only builds require no nvcc on the consumer.
The standalone device toolchain and parity producers still use CUDA tools.

## Portable PTX for explicit device testing

`TRITIUM_OXIDE_TARGET=sm_80` or `sm_75` selects a separate development
bundle with the same host ABI. The default for SM 89 remains the Ada bundle. Other
architectures retain the reference path unless explicitly selected.
Run inside a build slot with the producer toolchain below.

```bash
export TRITIUM_OXIDE_TARGET=sm_80
bash crates/tritium-cuda-kernels/build-images.sh "$CUDA_RUST" "$OUT"
export TRITIUM_CUDA_IMAGES="$OUT/images"
just nvcc-free
```

Use the complete bundle or extract `tritium-sm_80.tar` to a fresh directory.
Do not source the Ada per-module environment in this mode. The host checks
the portable digests, including the image identity for the tuning cache.
The backend refuses devices below the selected target. For SM 75 use the
same commands with `TRITIUM_OXIDE_TARGET=sm_75` and `tritium-sm_75.tar`.
The Turing kernels split matrix fragments and replace Ampere warp reductions.
See [ADR 0203](../../docs/adr/0203-turing-oxide.md) for validation scope.
Only the general BitNet graph is selected by default outside Ada. Successful assembly or driver JIT on a
4090 cannot qualify a different device. See [ADR 0202](../../docs/adr/0202-portable-oxide.md).

## Build the Ada bundle

Use Linux x86-64, CUDA 13, NVIDIA/cuda-rust at
6450374d9b346a46c0de11f283ebd4d8db036622 and Rust 1.99.1 with rustc-dev,
rust-src and llvm-tools. Run cargo oxide setup in the checkout's cuda-oxide
directory. Set CUDA_RUST to the checkout and OUT to a fresh external
directory. Run the commands below from the Tritium root in a build slot.

```bash
export CUDA_OXIDE_BACKEND="$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/target/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
bash crates/tritium-cuda-kernels/build-images.sh "$CUDA_RUST" "$OUT"
just install-ada "$OUT/images"
cargo test --locked -p tritium-cuda --features cuda --lib -- --test-threads=1
cargo test --locked -p tritium-cuda --features cuda --test salt_v2_stream --test salt_v2_g64 --test salt_v2_warp --test semantic_packed -- --test-threads=1
```

The canonical sources and assembly scripts live entirely in this crate.
The isolated device manifests share `device.lock`. The pinned compiler
wrapper stabilizes crate disambiguators when moving the checkout. Build
twice into different empty directories and compare `tritium-sm_89.tar`
byte for byte. Each archive contains PTX and a relative SHA256SUMS file.
Compiler outputs, absolute environment paths and the producer's host
toolchain stay out of the archive.

On another Ada consumer with a matching checkout, unpack a trusted build
in a fresh external directory and run the following in a build slot.

```bash
tar -xf "$ARCHIVE" -C "$IMAGES"
(cd "$IMAGES" && sha256sum --check --strict SHA256SUMS)
just install-ada "$IMAGES"
just nvcc-free
```

The checksums detect transfer errors. The installer separately checks
each image against the ABI digests pinned in the consumer source, including
the isolated qualification module. The archive is a development artifact
until it passes the applicable release gates.

The builder produces fifteen backend modules, the Qwen4 serving overlay
and a separate qualification-only image. The latter is embedded only
with the device-loss qualification feature. Never launch the trap outside
the existing armed qualification process. The gate and installer compile
the library without launching the trap. An explicit image list remains
available from `images/env.sh` for parity and rejection tests.

| Source | Opt-in variable | Coverage |
|---|---|---|
| qualification.rs | TRITIUM_QUALIFICATION_OXIDE_PTX | Feature-gated test-only context trap |
| qwen4.rs | TRITIUM_QWEN4_SERVING_PTX | Ada serving and packed MTP |
| general.rs | TRITIUM_GENERAL_OXIDE_PTX | Eager, batch, paged and tree decode, KV codecs, split attention, logits and sampling |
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
base uses the NVCC draft module only when attaching MTP. Force the NVCC backend for the reference. The two images have separate digest checks.

## NVCC-free migration gate

Run `just nvcc-free` inside a build slot from the workspace root
on Linux with strace. It uses the installed bundle or a complete explicit
list, forces build-script execution, traces the release build and rejects
compiler fallbacks or check-only stubs. The Rust gate also rejects opens
of CUDA C++ sources or headers under kernels/. Complete explicit image lists
resolve without probing nvcc. Only reference fallbacks track the corresponding
CUDA sources, and compatibility mode still checks the original decode source.

For the default packed graph
Tritium checks the actual Ada context, supported BitNet target or drafter
shape, TQ2 storage, FP32 KV, FP16 head and context capacity at load.
Other shapes use general Rust kernels. `TRITIUM_GEMV_PILOT=base` selects
that route explicitly, including for differential testing.

For differential testing, pass the matching reference and candidate to
the checker on a free GPU inside a build slot. It compares entry names,
parameter widths and mutable buffer contents. The fixtures include page
crossings, pad slots and empty splits. The ternary KV fixture uses exact
dyadic inputs because the legacy atomic sum can vary with execution order.
The Rust path uses an ordered group sum. Prefill v2 and v3 retain the
launch interface and arithmetic but use simpler row scheduling. Performance
equivalence across these paths has not been established.

```bash
python3 -B benches/oxide-parity/decode/general_check.py "$OUT/decode-compat.ptx" "$TRITIUM_GENERAL_OXIDE_PTX"
```

`just nvcc-free compat` accepts one external legacy decode PTX. It is
a compiler-free consumer build and still depends on C++ kernel code.
Generate this input separately on the producer with CUDA 13.5.79
and the matching decode.cu source. Both source and PTX hashes are
checked. Keep artifacts outside the repository.

```bash
nvcc -ptx crates/tritium-cuda/kernels/decode.cu -o "$OUT/decode-compat.ptx" \
  -gencode arch=compute_75,code=compute_75 -O3 --fmad=false -DTRITIUM_GEMV_PILOT
source "$OUT/images/env.sh"
unset TRITIUM_GENERAL_OXIDE_PTX
export TRITIUM_DECODE_COMPAT_PTX="$OUT/decode-compat.ptx"
just nvcc-free compat
bash tools/nvcc_free_rejections.sh
TRITIUM_NVCC_FREE=compat cargo test --locked --release -p tritium-cuda \
  --features cuda --lib -- --test-threads=1 resident_eat salt_v2_cuda_
```

Unset TRITIUM_DECODE_COMPAT_PTX for ordinary builds. The gate covers
the CUDA library build. Driver availability, runtime NVRTC, model quality
and the device-loss fault injector require separate checks.
