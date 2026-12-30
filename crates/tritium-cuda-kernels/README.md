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
python3 -B -m unittest scripts.tests.test_cuda_launch_abi scripts.tests.test_cuda_replacements
```

The [replacement map](../../docs/experiments/cuda/ada-replacements-20261224/README.md)
binds the 334 historical declarations to their Rust modules. Its test
requires only the checked-in launch records and the Rust sources.
It replaces the obsolete two-directory entry-name comparator.

The signature audit includes the fault-injection image without invoking
any driver functions. Numeric conformance, memory checks, hardware
qualification and source-pinned digest checks are independent obligations.
The 110-entry general decode comparison derives its fixtures from the
Rust declarations and accepts a separately supplied reference image.

## Install and select one bundle

A CUDA consumer embeds the complete Rust image set during the host build.
It needs a matching installation or an absolute `TRITIUM_CUDA_IMAGES`
directory. No device compiler runs during this step. CPU-only builds need
no installation. The installer validates all 17 modules, including the
separate qualification module, before switching a symlink under
`$XDG_DATA_HOME/tritium` (default `~/.local/share/tritium`). The ordinary
binary embeds 16 modules. Mixed image sets, old per-module overrides,
unknown hashes and `TRITIUM_CUDA_BACKEND=nvcc` fail the build.

| Detected compute capabilities | Bundle |
|---|---|
| All devices are 8.9 | sm_89 |
| Every device is at least 8.0, including mixed fleets | sm_80 |
| Oldest device is 7.5 through 7.9 | sm_75 |
| Probe unavailable or cross-compiling | sm_75 |

The first matching rule applies. A reported capability below 7.5 or a
malformed probe response fails closed. An explicit `TRITIUM_OXIDE_TARGET`
takes precedence over `CUDA_COMPUTE_CAP` and automatic detection. Detection
runs when Cargo executes the build script. Pin the target on shared caches.
The runtime refuses a device below the embedded image floor. Selection
and cross-assembly alone cannot qualify a physical GPU. Record the
bundle target and actual device separately. The RTX 4090 can run the
SM 75 and SM 80 compatibility checks for migration. Physical Turing
and Ampere qualification each require matching hardware. See
[ADR 0204](../../docs/adr/0204-rust-cuda-consumer.md) for bundle selection
and [ADR 0205](../../docs/adr/0205-ada-migration-criteria.md) for retirement
and rollback.

### Shared Cargo caches

Run Cargo from inside the checkout so it reads the workspace configuration.
The host kernel crate tracks the checkout directory and the release source
identity. Switching worktrees can otherwise reuse a build script compiled
with another worktree's pins when the input files predate the cached objects.
For a fixed mount such as `/io`, release builders supply the verified source
identity. Neither input can override a pin.

Use a fresh build directory when restoring older files into the same path
without a new source identity. Keep a bundle immutable once installed.
Changing files in place with preserved timestamps can evade Cargo's ordinary
change detection. Consumers outside the workspace should keep their build
directories separate across source revisions.

## Build and install a target bundle

Use Linux x86-64, CUDA 13, NVIDIA/cuda-rust at
6450374d9b346a46c0de11f283ebd4d8db036622 and Rust 1.99.1 with rustc-dev,
rust-src and llvm-tools. Run cargo oxide setup in the checkout's cuda-oxide
directory. Set CUDA_RUST to the checkout and OUT to a fresh external
directory. Run the commands below from the Tritium root in a build slot.

```bash
export TRITIUM_OXIDE_TARGET=sm_89  # or sm_80 or sm_75
export CUDA_OXIDE_BACKEND="$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/target/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
bash crates/tritium-cuda-kernels/build-images.sh "$CUDA_RUST" "$OUT"
just install-ada "$OUT/images"
cargo test --locked -p tritium-cuda --features cuda --lib -- --test-threads=1
cargo test --locked -p tritium-cuda --features cuda --test salt_v2_stream --test salt_v2_g64 --test salt_v2_warp --test semantic_packed -- --test-threads=1
```

The canonical sources and assembly scripts live entirely in this crate.
The isolated device manifests share `device.lock`. The pinned compiler
wrapper stabilizes crate disambiguators when moving the checkout.
`device.sh` fixes the device release profile per module. The packed
`decode` module requires incremental compilation for its pinned Rust
lowering. Other modules use the nonincremental profile. The script
also sets the compiler flags the backend requires. Without them rustc can
[copy a block barrier into divergent branches](../../docs/experiments/cuda/barrier-duplication-20261225/README.md).
The host build keeps its own settings. Build twice into different empty directories and
compare both target archives byte for byte. Use two fresh external
directories `A` and `B` with the compiler environment above. The
comparison requires the Python `blake3` module and CUDA 13 tools
`ptxas` and `cuobjdump` on `PATH`. It does not require a GPU.

```bash
for sm in sm_75 sm_80 sm_89; do
    export TRITIUM_OXIDE_TARGET="$sm"
    mkdir "$A/$sm" "$B/$sm"
    CARGO_INCREMENTAL=0 bash crates/tritium-cuda-kernels/build-images.sh "$CUDA_RUST" "$A/$sm"
    CARGO_INCREMENTAL=1 bash crates/tritium-cuda-kernels/build-images.sh "$CUDA_RUST" "$B/$sm"
    python3 -B crates/tritium-cuda-kernels/reproduce.py "$A/$sm" "$B/$sm" --target "$sm" > "$A/$sm.csv"
done
```

The verifier checks source pins and launch signatures, assembles
both sets, verifies the cubin targets and entry points, compares the
binaries, and reconstructs the archive from the verified PTX. Save the
module CSV and the archive hash printed to stderr with the build logs.
The comparison rejects reused files. Keep separate producer logs for
build provenance. Match the assembler version and flags when comparing
hashes across runs. This checker uses `ptxas -v -arch=sm_XX` because
the assembler records its options in the cubin. It never opens a CUDA
context.

Repeat the installation and digest checks for each target. Each archive
contains PTX and a relative SHA256SUMS file.
Compiler outputs, absolute environment paths and the producer's host
toolchain stay out of the archive.

On a consumer with a matching checkout, unpack a trusted build
in a fresh external directory and run the following in a build slot.

```bash
export TRITIUM_OXIDE_TARGET=sm_89  # match the archive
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
the library without launching the trap. The historical installer name
`install-ada` works with all three target values. It defaults to `sm_89`
when the target is unset. An empty or unsupported target, a retired
backend setting or a partial image override stops installation. Repeating
the install rechecks the content directory, including nested links.
Only the target selector is a symlink. On failure the installer leaves
the previous selector unchanged. SM 75 uses split MMA
fragments and warp shuffles as described in [ADR 0203](../../docs/adr/0203-turing-oxide.md).

| Source | Coverage |
|---|---|
| qualification.rs | Feature-gated test-only context trap |
| qwen4.rs | Serving and packed MTP |
| general.rs | Eager, batch, paged and tree decode, KV codecs, split attention, logits and sampling |
| eat.rs | Resident EAT-O validation and residual update |
| train.rs | Resident training operations |
| qtea.rs | QTEA projections |
| semantic.rs | Resident decoder, attention, mixer, packed operations and basis transforms |
| tq.rs | TQ2, TQ1, TB1 and legacy SALT |
| imma.rs | Activation quantization and ahead-of-time integer MMA |
| salt.rs | Exact, tiled, warp, stream, expert and gather operations |
| salt_mma.rs | FP16 and three-limb integer tensor cores and split-K reduction |
| deltanet.rs | Single-step and batched DeltaNet recurrence |
| qwen4_moe.rs | Expert routing, SwiGLU and combination |
| qwen35_decode.rs | Attention, convolution, DeltaNet preparation, basis, projection and sampling |
| qwen4_resident.rs | Resident execution including sparse attention, hyperconnections, expert grouping and low-rank corrections |
| dflash.rs | Draft attention, W4/W8 tensor cores, grouped convolution and selection |
| decode.rs | Packed BitNet graph |

The SALT MMA activation layouts are private to each image. Never mix a
split stage from one compiler with a consumer from another. Both TB1 entry
points share the same signed-bit decoder in Rust. Their names preserve the
existing ABI, without a distinct LUT optimization. Correctness tests do
not establish performance parity. See the [parity harness](../../benches/oxide-parity/decode/README.md)
for validation commands.

## Resident models and tuning

See [resident parity](../../benches/oxide-parity/resident/README.md) for the
Qwen and DFlash comparisons. The Rust IMMA image contains an anchor and
seven additional warp layouts generated from one const-generic kernel.
The tuner checks candidates against the host reference before timing
them. IMMA cache revision 7 binds a result to the PTX digest,
architecture, device UUID digest, reported CUDA API version and shape
bucket. A hit skips building the reference. An unknown driver version
keeps the fixed tile. A missing, corrupt or stale record causes the
configured policy to fall back or retune. Only positive finite times
for bit-exact tiles qualify. The BitNet graph uses its own tuning key
and retains the existing v5 record format. Both readers reject changed
checksums, unknown fields, invalid configurations and records over
4 KiB. Neither requires runtime compilation of CUDA C++.

The Qwen4 serving image supplies 49 entries for shared hot kernels and
the draft operations. The 33-entry resident image supplies QSA and
low-rank operations. Each image has a separate digest check.

## Rust-only migration gate

Run `just nvcc-free` inside a build slot on Linux with strace. It forces
the build script to run and traces the release build. The check uses
Cargo's artifact record for `tritium-cuda/build.rs` to identify the
executable across Cargo layouts. Exactly one invocation must read every
production Rust module under one image root. The build script checks
the digest pins. The trace checker inspects requested and resolved paths
in each process, including helpers. It rejects incomplete records and excludes the
qualification-only image from the expected set. Check-only stubs,
compiler fallback, a runtime compiler library and CUDA source reads fail
the gate. Test rejection paths with `bash tools/nvcc_free_rejections.sh`
and `bash tools/ada_policy.sh` against a matching Ada bundle. The first
command also tests warm Cargo builds. Run that part on its own with
`python3 -B tools/check_cuda_pin_cache.py` in a build slot after fetching
the locked dependencies. It uses a temporary workspace without a GPU.

### Trace execution on hardware

On a free Linux GPU with a matching Rust bundle, run `just cuda-runtime`
in a build slot after the build gate. The manual GPU workflow runs both.
Use `python3 -B tools/cuda_runtime.py --build-only` to prepare the test
binary without executing it. The script prints its SHA-256. A build-only
run supplies no hardware evidence.

Run `just cuda-sanitizers` on a free GPU to repeat the small consumer
regressions from the manual GPU workflow. It builds the release
`tritium-nn` tests and runs four Qwen4 and eight training adapter cases
under both memcheck and synccheck. The 256-wide model exercises a branch
that a full-width model can miss. The training tests cover invalid
device selection and checkpoint recovery. No model download is needed.
The command rejects skipped tests and requires a zero-error summary from
each tool. Keep the full `tritium-cuda` sanitizer runs as well.

The runtime check selects the Cargo-reported release unit test binary.
It runs 12 named tests covering image identity, residuals, embedding, logits, quantization,
normalization, RoPE, split attention, graphs, SALT, training gradients
and EAT-O state, resume and device tape. The image test rehashes
the 16 production modules, loads each through the driver and resolves
the 422 exported entries. It records the physical UUID, capability,
driver API version and image target. The verifier checks the ordered
module digests, per-module counts and any explicit target. Symbol
resolution only establishes that the driver can load each function.
Use the numerical suites to verify its behavior. The trace must show a real
driver library open. A skipped or missing case, a second executable,
a CUDA C++ source read or a runtime compiler library open fails the
check. It inspects requested filenames and resolved file descriptors.
The temporary traces are deleted after the check. This is a Linux
development check on those paths. Retain the separate full CUDA suite,
sanitizer runs, model comparisons and architecture qualification.

### Source policy and rollback

Run `just cuda-source-free` at the root of a clean Git checkout. CI
enforces this after checkout. The guard checks HEAD, the index and
non-ignored paths, rejects the retired directory and inventory, and
scans content for kernel declarations, launches and compiler calls.
The same content checks cover source crates and wheel payloads.
These static checks complement the compiler and execution traces.

[Historical controls](https://github.com/Quitetall/tritium/tree/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels)
are available in Git. The [retirement report](../../docs/experiments/cuda/retirement-20261227/README.md)
links the declaration map, counterexamples and independently checked
runs for the corrected images. Routine comparisons
use the CPU Rust references and two different Rust bundles. For a
regression restore a previously verified revision and the matching
bundle together, invalidate affected tuning caches and replay the
failing input. See [ADR 0205](../../docs/adr/0205-ada-migration-criteria.md)
for rollback and the separate physical hardware requirements.

### Packed graph selection

For the default packed graph
Tritium checks the actual Ada context, supported BitNet target or drafter
shape, TQ2 storage, FP32 KV, FP16 head and context capacity at load.
Other shapes use general Rust kernels. `TRITIUM_GEMV_PILOT=base` selects
that route explicitly, including for differential testing.

Set PARITY to the [Rust comparison driver](../../benches/oxide-parity/decode/README.md#decode-and-training-comparisons).
For differential testing, pass the matching reference and candidate to
the checker on a free GPU inside a build slot. It compares entry names,
parameter widths and mutable buffer contents. The fixtures include page
crossings, pad slots and empty splits. The ternary KV fixture uses exact
dyadic inputs because the legacy atomic sum can vary with execution order.
The Rust path uses an ordered group sum. Prefill v2 and v3 retain the
launch interface and arithmetic but use simpler row scheduling. Performance
equivalence across these paths has not been established.

```bash
python3 -B benches/oxide-parity/decode/general_check.py --oracle "$PARITY" "$REFERENCE" "$IMAGES/general/ptx/general.ptx"
```

Use a separately retained reference with verified provenance. The
compiler-free build test does not execute kernels. Driver availability,
runtime library tracing, model quality, performance and the armed
device-loss test each require separate evidence.

### Optional value module

The default 17-module inventory is unchanged. To use the opt-in
`tritium-cuda/value-adapter` feature, copy a complete target-specific
bundle to a fresh external directory, set the pinned CUDA Oxide backend
as for device.sh, and build the extension into that copy.

```sh
export TRITIUM_OXIDE_TARGET=sm_89
bash crates/tritium-cuda-kernels/build-value.sh "$OXIDE_TREE" "$NEW_ROOT"
TRITIUM_CUDA_IMAGES="$NEW_ROOT" cargo build -p tritium-cuda --features value-adapter
```

The extension has a separate five-entry inventory in value-launches.txt.
The build script verifies the original bundle ABI and new module ABI.
The consumer checks all required digests including the value module.
The normal installer does not distribute this optional module. Use a
new copy when rebuilding. No device compiler runs inside Cargo's host
build. Physical SM75 and SM80 qualification remains separate.
